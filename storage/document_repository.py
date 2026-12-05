"""
Document Repository: versioned document storage, hash tracking, and
dependency-aware invalidation of stale audit runs, summaries, findings, and metrics.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from schemas.document import (
    DataQualityStatus,
    ExtractionStatus,
    FinancialDocument,
    ProcessingStatus,
)
from schemas.money import format_money
from .database import DatabaseManager


def compute_content_hash(payload: Dict[str, Any]) -> str:
    canonical_bytes = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(canonical_bytes).hexdigest()


class DocumentRepository:
    """Manages documents, immutable versions, processing logs, and invalidation."""

    def __init__(self, db: DatabaseManager) -> None:
        self.db = db

    def save_document_version(
        self,
        doc: FinancialDocument,
        invalidation_reason: Optional[str] = None,
    ) -> FinancialDocument:
        """
        Store a new document or create a new version of an existing document.

        IMPORTANT (Section 11 & 16):
          If document_id already exists, increments version, marks older versions
          not current, AND invalidates all dependent audit_runs, financial_summaries,
          audit_findings, and computed_metrics so stale results are NEVER served.
        """
        now = datetime.now(timezone.utc).isoformat()
        raw_payload = doc.raw_fields if doc.raw_fields else doc.model_dump(mode="json")
        content_hash = doc.content_hash or compute_content_hash(raw_payload)
        doc.content_hash = content_hash

        with self.db.connect() as conn:
            row = conn.execute(
                "SELECT current_version FROM documents WHERE document_id = ?",
                (doc.document_id,),
            ).fetchone()

            if row is None:
                version = 1
                doc.version = version
                conn.execute(
                    """
                    INSERT INTO documents (
                        document_id, statement_id, document_type, account_reference,
                        currency, current_version, processing_status, extraction_status,
                        data_quality_status, created_at_utc, updated_at_utc
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        doc.document_id,
                        doc.statement_id,
                        doc.document_type,
                        doc.account_reference,
                        doc.currency,
                        version,
                        ProcessingStatus.INGESTED.value,
                        doc.extraction_status.value,
                        doc.data_quality_status.value,
                        now,
                        now,
                    ),
                )
            else:
                prev_version = int(row["current_version"])
                version = prev_version + 1
                doc.version = version
                reason = invalidation_reason or f"Document replaced/updated to version {version}"

                # Mark previous document versions non-current
                conn.execute(
                    "UPDATE document_versions SET is_current = 0 WHERE document_id = ?",
                    (doc.document_id,),
                )
                # Dependency-aware invalidation of all dependent calculations & audit findings
                self._invalidate_dependents_in_conn(conn, doc.document_id, reason, now)

                conn.execute(
                    """
                    UPDATE documents
                    SET statement_id = ?, document_type = ?, account_reference = ?,
                        currency = ?, current_version = ?, processing_status = ?,
                        extraction_status = ?, data_quality_status = ?, updated_at_utc = ?
                    WHERE document_id = ?
                    """,
                    (
                        doc.statement_id,
                        doc.document_type,
                        doc.account_reference,
                        doc.currency,
                        version,
                        ProcessingStatus.INVALIDATED.value,
                        doc.extraction_status.value,
                        doc.data_quality_status.value,
                        now,
                        doc.document_id,
                    ),
                )

            conn.execute(
                """
                INSERT INTO document_versions (
                    document_id, version, content_hash, source_filename, extraction_method,
                    statement_period, opening_balance, reported_closing_balance,
                    reported_total_credits, reported_total_debits, reported_transaction_count,
                    expected_references_json, metadata_json, raw_document_json,
                    is_current, ingested_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?)
                """,
                (
                    doc.document_id,
                    version,
                    content_hash,
                    doc.source_filename,
                    doc.extraction_method,
                    doc.statement_period,
                    format_money(doc.opening_balance, doc.currency),
                    format_money(doc.reported_closing_balance, doc.currency),
                    format_money(doc.reported_total_credits, doc.currency),
                    format_money(doc.reported_total_debits, doc.currency),
                    doc.reported_transaction_count,
                    json.dumps(doc.expected_references) if doc.expected_references is not None else None,
                    json.dumps(doc.metadata),
                    json.dumps(raw_payload, default=str),
                    now,
                ),
            )

            conn.execute(
                """
                INSERT INTO processing_logs (
                    document_id, document_version, audit_run_id, event_type, status,
                    message, details_json, created_at_utc
                ) VALUES (?, ?, NULL, 'DOCUMENT_INGESTED', 'OK', ?, ?, ?)
                """,
                (
                    doc.document_id,
                    version,
                    f"Ingested document '{doc.document_id}' version {version} (hash={content_hash[:12]}).",
                    json.dumps({"source_filename": doc.source_filename, "extraction_method": doc.extraction_method}),
                    now,
                ),
            )

        return doc

    def invalidate_document(self, document_id: str, reason: str) -> None:
        """Explicitly invalidate all current computed artifacts for a document."""
        now = datetime.now(timezone.utc).isoformat()
        with self.db.connect() as conn:
            self._invalidate_dependents_in_conn(conn, document_id, reason, now)
            conn.execute(
                "UPDATE documents SET processing_status = ?, updated_at_utc = ? WHERE document_id = ?",
                (ProcessingStatus.INVALIDATED.value, now, document_id),
            )

    @staticmethod
    def _invalidate_dependents_in_conn(conn, document_id: str, reason: str, now: str) -> None:
        conn.execute(
            """
            UPDATE audit_runs
            SET is_current = 0, invalidated_at_utc = ?, invalidation_reason = ?
            WHERE document_id = ? AND is_current = 1
            """,
            (now, reason, document_id),
        )
        conn.execute(
            "UPDATE financial_summaries SET is_current = 0 WHERE document_id = ? AND is_current = 1",
            (document_id,),
        )
        conn.execute(
            "UPDATE audit_findings SET is_current = 0 WHERE document_id = ? AND is_current = 1",
            (document_id,),
        )
        conn.execute(
            "UPDATE computed_metrics SET is_current = 0 WHERE document_id = ? AND is_current = 1",
            (document_id,),
        )
        conn.execute(
            """
            INSERT INTO processing_logs (
                document_id, document_version, audit_run_id, event_type, status,
                message, details_json, created_at_utc
            ) VALUES (?, NULL, NULL, 'DEPENDENTS_INVALIDATED', 'OK', ?, ?, ?)
            """,
            (
                document_id,
                f"Invalidated stale runs/summaries/findings/metrics for '{document_id}': {reason}",
                json.dumps({"reason": reason}),
                now,
            ),
        )

    def update_processing_statuses(
        self,
        document_id: str,
        processing_status: ProcessingStatus,
        extraction_status: ExtractionStatus,
        data_quality_status: DataQualityStatus,
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self.db.connect() as conn:
            conn.execute(
                """
                UPDATE documents
                SET processing_status = ?, extraction_status = ?,
                    data_quality_status = ?, updated_at_utc = ?
                WHERE document_id = ?
                """,
                (
                    processing_status.value,
                    extraction_status.value,
                    data_quality_status.value,
                    now,
                    document_id,
                ),
            )

    def get_document(self, document_id: str, version: Optional[int] = None) -> Optional[FinancialDocument]:
        with self.db.connect() as conn:
            doc_row = conn.execute(
                "SELECT * FROM documents WHERE document_id = ?",
                (document_id,),
            ).fetchone()
            if doc_row is None:
                return None

            target_ver = version if version is not None else int(doc_row["current_version"])
            ver_row = conn.execute(
                "SELECT * FROM document_versions WHERE document_id = ? AND version = ?",
                (document_id, target_ver),
            ).fetchone()
            if ver_row is None:
                return None

            raw_doc = json.loads(ver_row["raw_document_json"])
            doc = FinancialDocument.from_raw_dict(
                raw_doc,
                document_id=document_id,
                extraction_method=ver_row["extraction_method"],
                source_filename=ver_row["source_filename"],
                content_hash=ver_row["content_hash"],
            )
            doc.version = target_ver
            doc.processing_status = ProcessingStatus(doc_row["processing_status"])
            doc.extraction_status = ExtractionStatus(doc_row["extraction_status"])
            doc.data_quality_status = DataQualityStatus(doc_row["data_quality_status"])
            return doc

    def list_documents(self) -> List[Dict[str, Any]]:
        with self.db.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM documents ORDER BY updated_at_utc DESC"
            ).fetchall()
            return [dict(r) for r in rows]

    def get_processing_logs(self, document_id: str) -> List[Dict[str, Any]]:
        with self.db.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM processing_logs WHERE document_id = ? ORDER BY log_id ASC",
                (document_id,),
            ).fetchall()
            return [dict(r) for r in rows]
