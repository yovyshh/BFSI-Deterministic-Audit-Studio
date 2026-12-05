"""
Audit Report Builder & JSON Exporter.

Assembles full traceable audit reports from the SQLite Financial Knowledge Store
(document metadata, version history, financial summary, analytics, audit run,
findings, validation issues, and processing logs).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

from config import ENGINE_NAME, ENGINE_VERSION, REPORTS_DIR
from storage.audit_repository import AuditRepository
from storage.database import DatabaseManager
from storage.document_repository import DocumentRepository
from storage.financial_repository import FinancialRepository
from storage.transaction_repository import TransactionRepository


class AuditReportBuilder:
    """Builds and exports full JSON audit reports from SQLite."""

    def __init__(self, db: DatabaseManager) -> None:
        self.doc_repo = DocumentRepository(db)
        self.txn_repo = TransactionRepository(db)
        self.fin_repo = FinancialRepository(db)
        self.audit_repo = AuditRepository(db)

    def build_report(self, document_id: str) -> Dict[str, Any]:
        doc = self.doc_repo.get_document(document_id)
        if doc is None:
            raise KeyError(f"Document '{document_id}' not found.")

        return {
            "engine": {"name": ENGINE_NAME, "version": ENGINE_VERSION},
            "document": {
                "document_id": doc.document_id,
                "statement_id": doc.statement_id,
                "version": doc.version,
                "document_type": doc.document_type,
                "account_reference": doc.account_reference,
                "currency": doc.currency,
                "extraction_method": doc.extraction_method,
                "extraction_status": doc.extraction_status.value,
                "data_quality_status": doc.data_quality_status.value,
                "processing_status": doc.processing_status.value,
                "content_hash": doc.content_hash,
                "source_filename": doc.source_filename,
            },
            "current_audit_run": self.audit_repo.get_current_audit_run(document_id),
            "financial_summary": self.fin_repo.get_current_summary(document_id),
            "transaction_analytics": self.fin_repo.get_current_metrics(document_id),
            "audit_findings": self.audit_repo.get_current_findings(document_id),
            "transactions": [t.model_dump(mode="json") for t in self.txn_repo.get_transactions(document_id)],
            "audit_run_history_count": len(self.audit_repo.get_all_audit_runs(document_id)),
            "processing_logs": self.doc_repo.get_processing_logs(document_id),
        }

    def export_json(self, document_id: str, output_path: Path | None = None) -> Path:
        report = self.build_report(document_id)
        target = output_path or (REPORTS_DIR / f"{document_id}_full_audit_report.json")
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2, ensure_ascii=False, default=str)
        return target
