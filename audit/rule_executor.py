"""
Audit Rule Executor & Stage-A Compute-First Precomputation Pipeline.

When a document is processed (Stage A):
  1. Load normalized document from SQLite knowledge store.
  2. Run 3-layer validation (Input, Extraction, Financial).
  3. Precompute FinancialSummary and TransactionAnalytics.
  4. Execute all deterministic rules in the selected Audit Profile with
     exception isolation and per-rule timing.
  5. Persist audit run, rule versions, findings, summary, and analytics.
  6. Mark document status = PROCESSED and ready for Stage-B querying.
"""

from __future__ import annotations

import logging
import time
import uuid
from typing import Any, Dict, List, Optional, Sequence, Tuple

from config import DEFAULT_MIN_EXTRACTION_CONFIDENCE
from computation.aggregation_engine import AggregationEngine
from computation.reconciliation_engine import ReconciliationEngine
from schemas.audit_finding import AuditFinding, AuditRunSummary
from schemas.document import AuditStatus, FinancialDocument, ProcessingStatus
from schemas.financial_summary import FinancialSummary, TransactionAnalytics
from storage.audit_repository import AuditRepository
from storage.database import DatabaseManager
from storage.document_repository import DocumentRepository
from storage.financial_repository import FinancialRepository
from validation.financial_validator import FinancialValidator
from validation.input_validator import ValidationBundle
from .audit_profiles import get_profile_rules
from .finding_generator import FindingGenerator
from .rule_registry import RuleRegistry

logger = logging.getLogger("bfsi_engine.audit")


class AuditRuleExecutor:
    """Executes selected versioned deterministic audit rules with exception isolation."""

    def __init__(self, registry: Optional[RuleRegistry] = None) -> None:
        self.registry = registry or RuleRegistry.create_default()

    def execute_rules(
        self,
        doc: FinancialDocument,
        val_bundle: ValidationBundle,
        rule_ids: Sequence[str],
        audit_run_id: str,
        context: Optional[Dict[str, Any]] = None,
    ) -> List[AuditFinding]:
        ctx = dict(context or {})
        findings: List[AuditFinding] = []

        for rid in rule_ids:
            t0 = time.perf_counter()
            try:
                rule = self.registry.get(rid)
                finding = rule.func(doc, val_bundle, ctx, audit_run_id)
                finding.execution_time_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            except Exception as exc:  # noqa: BLE001
                elapsed = round((time.perf_counter() - t0) * 1000.0, 3)
                logger.exception("Rule '%s' failed with unexpected error: %s", rid, exc)
                finding = AuditFinding(
                    finding_id=f"FND-{rid}-{uuid.uuid4().hex[:8]}",
                    audit_run_id=audit_run_id,
                    document_id=doc.document_id,
                    document_version=doc.version,
                    rule_id=rid,
                    rule_name=rid,
                    rule_version="unknown",
                    category="runtime",
                    severity="high",
                    status=AuditStatus.REVIEW,
                    reason_code="RULE_EXECUTION_ERROR",
                    summary=f"Rule '{rid}' encountered an unexpected exception: {exc}",
                    limitations=[f"Exception isolated by executor: {type(exc).__name__}"],
                    execution_time_ms=elapsed,
                )
            findings.append(finding)
        return findings


class PrecomputationPipeline:
    """
    STAGE A: Automatic Compute-First Document Processing & Precomputation Pipeline.
    """

    def __init__(
        self,
        db: DatabaseManager,
        registry: Optional[RuleRegistry] = None,
        min_confidence: float = DEFAULT_MIN_EXTRACTION_CONFIDENCE,
    ) -> None:
        self.db = db
        self.registry = registry or RuleRegistry.create_default()
        self.executor = AuditRuleExecutor(registry=self.registry)
        self.doc_repo = DocumentRepository(db)
        self.fin_repo = FinancialRepository(db)
        self.audit_repo = AuditRepository(db)
        self.min_confidence = min_confidence

        # Register all known rule versions in SQLite catalog
        for meta in self.registry.list_metadata():
            self.audit_repo.register_rule_version(meta)

    def process_document(
        self,
        document_id: str,
        profile_name: str = "BANK_STATEMENT_INTEGRITY",
        comparison_document_id: Optional[str] = None,
        expected_references: Optional[List[str]] = None,
        custom_rule_ids: Optional[Sequence[str]] = None,
    ) -> Tuple[AuditRunSummary, FinancialSummary, TransactionAnalytics, List[AuditFinding]]:
        """
        Run full Stage-A precomputation and audit rules for a stored document,
        persisting all verified summaries, analytics, and audit findings to SQLite.
        """
        doc = self.doc_repo.get_document(document_id)
        if doc is None:
            raise KeyError(f"Document '{document_id}' not found in knowledge store.")

        if profile_name == "BANK_STATEMENT_INTEGRITY" and doc.document_profile.value == "INVOICE_OR_LEDGER":
            profile_name = "INVOICE_VERIFICATION"

        comp_doc: Optional[FinancialDocument] = None
        if comparison_document_id:
            comp_doc = self.doc_repo.get_document(comparison_document_id)
            if comp_doc is None:
                raise KeyError(f"Comparison document '{comparison_document_id}' not found in knowledge store.")

        audit_run_id = f"RUN-{doc.document_id}-v{doc.version}-{uuid.uuid4().hex[:8]}"

        # 1. Three-layer validation
        val_bundle = FinancialValidator.run_all_validations(doc, min_confidence=self.min_confidence)

        # 2. Precompute deterministic financial aggregates & reconciliation
        agg = AggregationEngine.compute_aggregates(doc)
        rec = ReconciliationEngine.reconcile(doc)

        calc_net = agg["net_movement"]
        rep_net_implied = (
            (doc.reported_total_credits - doc.reported_total_debits)
            if (doc.reported_total_credits is not None and doc.reported_total_debits is not None)
            else None
        )
        net_distortion = (rep_net_implied - calc_net) if rep_net_implied is not None else None

        non_contra_inc = None
        non_contra_exp = None
        if doc.document_profile.value in {"INCOME_EXPENDITURE", "RECEIPTS_PAYMENTS"}:
            from domain_audit.income_expenditure import analyze_income_expenditure
            from decimal import Decimal

            ie = analyze_income_expenditure(doc)
            non_contra_inc = Decimal(ie["contra_and_operating_ratios"]["adjusted_non_salary_inflows"])
            non_contra_exp = Decimal(ie["contra_and_operating_ratios"]["adjusted_non_salary_outflows"])

        summary = FinancialSummary(
            document_id=doc.document_id,
            document_version=doc.version,
            audit_run_id=audit_run_id,
            currency=doc.currency or "UNKNOWN",
            opening_balance=doc.opening_balance,
            reported_closing_balance=doc.reported_closing_balance,
            calculated_closing_balance=rec["expected_closing_balance"],
            closing_balance_variance=rec["variance"],
            total_credits=agg["total_credits"],
            total_debits=agg["total_debits"],
            net_movement=calc_net,
            calculated_net_movement=calc_net,
            reported_net_movement_implied=rep_net_implied,
            net_movement_distortion=net_distortion,
            non_contra_income=non_contra_inc,
            non_contra_expenditure=non_contra_exp,
            gross_volume=agg["gross_volume"],
            transaction_count=agg["transaction_count"],
            credit_transaction_count=agg["credit_transaction_count"],
            debit_transaction_count=agg["debit_transaction_count"],
            zero_value_transaction_count=agg["zero_value_transaction_count"],
            missing_amount_transaction_count=agg["missing_amount_transaction_count"],
        )

        analytics = TransactionAnalytics(
            document_id=doc.document_id,
            document_version=doc.version,
            audit_run_id=audit_run_id,
            currency=doc.currency or "UNKNOWN",
            highest_credit=agg["highest_credit"],
            highest_debit=agg["highest_debit"],
            lowest_credit=agg["lowest_credit"],
            lowest_debit=agg["lowest_debit"],
            average_transaction_value=agg["average_transaction_value"],
            average_credit_value=agg["average_credit_value"],
            average_debit_value=agg["average_debit_value"],
            daily_totals=agg["daily_totals"],
            monthly_totals=agg["monthly_totals"],
            grouped_by_channel=agg["grouped_by_channel"],
        )

        # 3. Execute deterministic audit profile rules
        rule_ids = list(custom_rule_ids) if custom_rule_ids is not None else get_profile_rules(profile_name)
        context = {
            "aggregates": agg,
            "reconciliation": rec,
            "comparison_document": comp_doc,
            "expected_references": expected_references,
        }
        findings = self.executor.execute_rules(
            doc=doc,
            val_bundle=val_bundle,
            rule_ids=rule_ids,
            audit_run_id=audit_run_id,
            context=context,
        )

        # 4. Summarize run & persist to SQLite knowledge store
        run_summary = FindingGenerator.summarize_run(
            audit_run_id=audit_run_id,
            doc=doc,
            profile_name=profile_name,
            val_bundle=val_bundle,
            findings=findings,
        )
        self.audit_repo.save_audit_run(
            run_summary=run_summary,
            findings=findings,
            validation_issues=[i.model_dump() for i in val_bundle.issues],
        )
        self.fin_repo.save_summary(summary)
        self.fin_repo.save_analytics(analytics)
        non_sub = [t for t in doc.transactions if not t.is_subtotal_row]
        zero_numeric_schedule = len(non_sub) >= 3 and not any(
            (t.amount is not None or (t.debit is not None and t.debit > 0) or (t.credit is not None and t.credit > 0))
            for t in non_sub
        )
        proc_status = (
            ProcessingStatus.AWAITING_HUMAN_REVIEW
            if (val_bundle.extraction_status.value == "INVALID" or zero_numeric_schedule)
            else ProcessingStatus.PROCESSED
        )
        self.doc_repo.update_processing_statuses(
            document_id=doc.document_id,
            processing_status=proc_status,
            extraction_status=val_bundle.extraction_status,
            data_quality_status=val_bundle.data_quality_status,
        )

        return run_summary, summary, analytics, findings
