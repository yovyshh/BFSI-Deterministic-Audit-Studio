"""
Audit Repository: stores immutable audit runs, rule versions, audit findings,
and query/on-demand calculation logs. Preserves historical runs when invalidated.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from schemas.audit_finding import AuditFinding, AuditRunSummary, RuleMetadata
from schemas.query import OnDemandCalculationRecord
from .database import DatabaseManager


class AuditRepository:
    """Persists audit runs, findings, rule versions, and query logs."""

    def __init__(self, db: DatabaseManager) -> None:
        self.db = db

    def register_rule_version(self, meta: RuleMetadata) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self.db.connect() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO rule_versions (
                    rule_id, version, rule_name, category, severity,
                    execution_mode, description, registered_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    meta.rule_id,
                    meta.version,
                    meta.rule_name,
                    meta.category,
                    meta.severity,
                    meta.execution,
                    meta.description,
                    now,
                ),
            )

    def save_audit_run(
        self,
        run_summary: AuditRunSummary,
        findings: List[AuditFinding],
        validation_issues: List[Dict[str, Any]],
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self.db.connect() as conn:
            # Mark prior runs for this document non-current (preserving history)
            conn.execute(
                "UPDATE audit_runs SET is_current = 0 WHERE document_id = ? AND is_current = 1",
                (run_summary.document_id,),
            )
            conn.execute(
                "UPDATE audit_findings SET is_current = 0 WHERE document_id = ? AND is_current = 1",
                (run_summary.document_id,),
            )

            conn.execute(
                """
                INSERT INTO audit_runs (
                    audit_run_id, document_id, document_version, profile_name,
                    engine_version, extraction_status, data_quality_status,
                    overall_audit_status, status_counts_json, confirmed_failures_json,
                    review_items_json, validation_issues_json, is_current, created_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?)
                """,
                (
                    run_summary.audit_run_id,
                    run_summary.document_id,
                    run_summary.document_version,
                    run_summary.profile_name,
                    run_summary.engine_version,
                    run_summary.extraction_status.value,
                    run_summary.data_quality_status.value,
                    run_summary.overall_audit_status.value,
                    json.dumps(run_summary.status_counts),
                    json.dumps(run_summary.confirmed_failures),
                    json.dumps(run_summary.review_items),
                    json.dumps(validation_issues),
                    run_summary.created_at_utc,
                ),
            )

            for f in findings:
                conn.execute(
                    """
                    INSERT INTO audit_findings (
                        finding_id, audit_run_id, document_id, document_version,
                        rule_id, rule_name, rule_version, category, severity,
                        status, reason_code, summary, expected_value_json,
                        actual_value_json, variance_json, calculation_inputs_json,
                        calculated_values_json, evidence_refs_json, limitations_json,
                        execution_time_ms, is_current
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1)
                    """,
                    (
                        f.finding_id,
                        f.audit_run_id,
                        f.document_id,
                        f.document_version,
                        f.rule_id,
                        f.rule_name,
                        f.rule_version,
                        f.category,
                        f.severity,
                        f.status.value,
                        f.reason_code,
                        f.summary,
                        json.dumps(f.expected_value),
                        json.dumps(f.actual_value),
                        json.dumps(f.variance),
                        json.dumps(f.calculation_inputs),
                        json.dumps(f.calculated_values),
                        json.dumps(f.evidence_refs),
                        json.dumps(f.limitations),
                        f.execution_time_ms,
                    ),
                )

            conn.execute(
                """
                INSERT INTO processing_logs (
                    document_id, document_version, audit_run_id, event_type, status,
                    message, details_json, created_at_utc
                ) VALUES (?, ?, ?, 'AUDIT_RUN_COMPLETED', ?, ?, ?, ?)
                """,
                (
                    run_summary.document_id,
                    run_summary.document_version,
                    run_summary.audit_run_id,
                    run_summary.overall_audit_status.value,
                    f"Completed audit run {run_summary.audit_run_id} (profile={run_summary.profile_name}).",
                    json.dumps(run_summary.status_counts),
                    now,
                ),
            )

    def get_current_audit_run(self, document_id: str) -> Optional[Dict[str, Any]]:
        with self.db.connect() as conn:
            row = conn.execute(
                """
                SELECT * FROM audit_runs
                WHERE document_id = ? AND is_current = 1
                ORDER BY created_at_utc DESC LIMIT 1
                """,
                (document_id,),
            ).fetchone()
            return self._deserialize_run(row) if row else None

    def get_all_audit_runs(self, document_id: str) -> List[Dict[str, Any]]:
        with self.db.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM audit_runs WHERE document_id = ? ORDER BY created_at_utc ASC",
                (document_id,),
            ).fetchall()
            return [self._deserialize_run(r) for r in rows]

    def get_current_findings(
        self,
        document_id: str,
        rule_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        with self.db.connect() as conn:
            if rule_id:
                rows = conn.execute(
                    """
                    SELECT * FROM audit_findings
                    WHERE document_id = ? AND is_current = 1 AND rule_id = ?
                    ORDER BY finding_id ASC
                    """,
                    (document_id, rule_id),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT * FROM audit_findings
                    WHERE document_id = ? AND is_current = 1
                    ORDER BY rule_id ASC
                    """,
                    (document_id,),
                ).fetchall()
            return [self._deserialize_finding(r) for r in rows]

    def log_query_or_calculation(
        self,
        request_id: str,
        document_ids: List[str],
        query_category: str,
        user_question: str,
        is_hypothetical: bool = False,
        formula: Optional[str] = None,
        inputs: Optional[Dict[str, Any]] = None,
        outputs: Optional[Dict[str, Any]] = None,
        evidence_refs: Optional[List[str]] = None,
        answer_status: Optional[str] = None,
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self.db.connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO query_and_calculation_logs (
                    request_id, document_ids_json, query_category, user_question,
                    is_hypothetical, formula, inputs_json, outputs_json,
                    evidence_refs_json, answer_status, created_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    request_id,
                    json.dumps(document_ids),
                    query_category,
                    user_question,
                    1 if is_hypothetical else 0,
                    formula,
                    json.dumps(inputs or {}, default=str),
                    json.dumps(outputs or {}, default=str),
                    json.dumps(evidence_refs or []),
                    answer_status,
                    now,
                ),
            )

    def log_on_demand_record(self, rec: OnDemandCalculationRecord, user_question: str) -> None:
        self.log_query_or_calculation(
            request_id=rec.request_id,
            document_ids=rec.document_ids,
            query_category="ON_DEMAND_CALCULATION",
            user_question=user_question,
            is_hypothetical=rec.is_hypothetical,
            formula=rec.formula,
            inputs=rec.input_values,
            outputs=rec.output_values,
            evidence_refs=rec.evidence_references,
            answer_status="COMPUTED",
        )

    def log_qa_audit(
        self,
        qa_id: str,
        run_id: Optional[str],
        document_id: Optional[str],
        question: str,
        planner_json: Any,
        execution_bundle_json: Any,
        verifier_status: str,
        verifier_errors: Optional[List[str]] = None,
        model_name: Optional[str] = None,
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self.db.connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO qa_audit_logs (
                    qa_id, run_id, document_id, question, planner_json,
                    execution_bundle_json, verifier_status, verifier_errors_json,
                    model_name, created_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    qa_id,
                    run_id,
                    document_id,
                    question,
                    json.dumps(planner_json, default=str) if planner_json is not None else None,
                    json.dumps(execution_bundle_json, default=str) if execution_bundle_json is not None else None,
                    verifier_status,
                    json.dumps(verifier_errors or []),
                    model_name,
                    now,
                ),
            )

    def get_qa_audit_logs(self, document_id: Optional[str] = None, limit: int = 50) -> List[Dict[str, Any]]:
        with self.db.connect() as conn:
            if document_id:
                rows = conn.execute(
                    "SELECT * FROM qa_audit_logs WHERE document_id = ? ORDER BY created_at_utc DESC LIMIT ?",
                    (document_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM qa_audit_logs ORDER BY created_at_utc DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            return [dict(r) for r in rows]

    @staticmethod
    def _deserialize_run(row) -> Dict[str, Any]:
        d = dict(row)
        d["status_counts"] = json.loads(d.pop("status_counts_json"))
        d["confirmed_failures"] = json.loads(d.pop("confirmed_failures_json"))
        d["review_items"] = json.loads(d.pop("review_items_json"))
        d["validation_issues"] = json.loads(d.pop("validation_issues_json"))
        d["is_current"] = bool(d["is_current"])
        return d

    @staticmethod
    def _deserialize_finding(row) -> Dict[str, Any]:
        d = dict(row)
        for col in (
            "expected_value_json",
            "actual_value_json",
            "variance_json",
            "calculation_inputs_json",
            "calculated_values_json",
            "evidence_refs_json",
            "limitations_json",
        ):
            target = col.replace("_json", "")
            d[target] = json.loads(d.pop(col)) if d[col] is not None else None
        d["is_current"] = bool(d["is_current"])
        return d
