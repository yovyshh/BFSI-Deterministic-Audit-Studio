"""
Lightweight Versioned Audit Rule Registry.

Every rule is an independently testable, deterministic Python unit with
explicit metadata (rule_id, rule_name, category, version, severity, execution).
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
from typing import Any, Callable, Dict, List, Optional

from config import DEFAULT_VARIANCE_TOLERANCE, ZERO_DECIMAL
from computation.aggregation_engine import AggregationEngine
from computation.balance_engine import BalanceEngine
from computation.duplicate_detection import DuplicateDetectionEngine
from computation.reconciliation_engine import ReconciliationEngine
from computation.transaction_matching import TransactionMatchingEngine
from schemas.audit_finding import AuditFinding, RuleMetadata
from schemas.document import AuditStatus, DataQualityStatus, DocumentProfile, ExtractionStatus, FinancialDocument
from schemas.money import format_money
from validation.input_validator import ValidationBundle

RuleFunc = Callable[[FinancialDocument, ValidationBundle, Dict[str, Any], str], AuditFinding]


@dataclass
class AuditRule:
    metadata: RuleMetadata
    func: RuleFunc


def _make_finding(
    meta: RuleMetadata,
    doc: FinancialDocument,
    audit_run_id: str,
    status: AuditStatus,
    reason_code: str,
    summary: str,
    expected_value: Any = None,
    actual_value: Any = None,
    variance: Any = None,
    calculation_inputs: Optional[Dict[str, Any]] = None,
    calculated_values: Optional[Dict[str, Any]] = None,
    evidence_refs: Optional[List[Dict[str, Any]]] = None,
    limitations: Optional[List[str]] = None,
) -> AuditFinding:
    return AuditFinding(
        finding_id=f"FND-{meta.rule_id}-{uuid.uuid4().hex[:8]}",
        audit_run_id=audit_run_id,
        document_id=doc.document_id,
        document_version=doc.version,
        rule_id=meta.rule_id,
        rule_name=meta.rule_name,
        rule_version=meta.version,
        category=meta.category,
        severity=meta.severity,
        status=status,
        reason_code=reason_code,
        summary=summary,
        expected_value=expected_value,
        actual_value=actual_value,
        variance=variance,
        calculation_inputs=calculation_inputs or {},
        calculated_values=calculated_values or {},
        evidence_refs=evidence_refs or [],
        limitations=limitations or [],
    )


# ---------------------------------------------------------------------------
# Built-in Deterministic Audit Rules
# ---------------------------------------------------------------------------

META_QUAL_001 = RuleMetadata(
    rule_id="QUAL-001",
    rule_name="Extraction & Financial Data Quality Gate",
    category="data_quality",
    version="1.0",
    severity="high",
    execution="deterministic",
    description="Validates structural completeness, dates, Decimal syntax, currency consistency, and OCR reliability.",
)


def _rule_qual_001(
    doc: FinancialDocument,
    val_bundle: ValidationBundle,
    context: Dict[str, Any],
    audit_run_id: str,
) -> AuditFinding:
    issue_dicts = [i.model_dump() for i in val_bundle.issues]
    blocking = [i for i in val_bundle.issues if i.severity == "ERROR"]
    reviews = [i for i in val_bundle.issues if i.severity == "REVIEW"]

    calc = {
        "extraction_status": val_bundle.extraction_status.value,
        "data_quality_status": val_bundle.data_quality_status.value,
        "error_count": len(blocking),
        "review_count": len(reviews),
        "total_issues": len(issue_dicts),
    }

    if val_bundle.extraction_status == ExtractionStatus.INVALID or blocking:
        return _make_finding(
            META_QUAL_001,
            doc,
            audit_run_id,
            status=AuditStatus.REVIEW,
            reason_code="DATA_QUALITY_ERRORS_REQUIRE_REVIEW",
            summary=(
                f"Detected {len(blocking)} blocking data/extraction error(s) and {len(reviews)} review flag(s). "
                f"Extraction={val_bundle.extraction_status.value}, Quality={val_bundle.data_quality_status.value}."
            ),
            expected_value="ACCEPTABLE / COMPLETE",
            actual_value=f"{val_bundle.extraction_status.value} / {val_bundle.data_quality_status.value}",
            calculated_values=calc,
            evidence_refs=issue_dicts,
            limitations=["Underlying document data has invalid or corrupted fields; manual verification required."],
        )

    if val_bundle.extraction_status != ExtractionStatus.ACCEPTABLE or val_bundle.data_quality_status != DataQualityStatus.COMPLETE:
        return _make_finding(
            META_QUAL_001,
            doc,
            audit_run_id,
            status=AuditStatus.REVIEW,
            reason_code="DATA_QUALITY_UNCERTAIN",
            summary=(
                f"Extraction={val_bundle.extraction_status.value}, "
                f"DataQuality={val_bundle.data_quality_status.value} ({len(reviews)} review flag(s))."
            ),
            expected_value="ACCEPTABLE / COMPLETE",
            actual_value=f"{val_bundle.extraction_status.value} / {val_bundle.data_quality_status.value}",
            calculated_values=calc,
            evidence_refs=issue_dicts,
            limitations=["Audit calculations retain uncertainty until low-confidence or missing inputs are verified."],
        )

    return _make_finding(
        META_QUAL_001,
        doc,
        audit_run_id,
        status=AuditStatus.PASS,
        reason_code="DATA_QUALITY_ACCEPTABLE",
        summary="Document passed input, extraction quality, and financial safety validation.",
        expected_value="ACCEPTABLE / COMPLETE",
        actual_value="ACCEPTABLE / COMPLETE",
        calculated_values=calc,
    )


META_BAL_001 = RuleMetadata(
    rule_id="BAL-001",
    rule_name="Credit/Debit Aggregation & Reported Totals Tally",
    category="ledger_integrity",
    version="1.0",
    severity="high",
    execution="deterministic",
    description="Sums credits, debits, and transaction counts with Decimal and verifies against reported totals when present.",
)


def _rule_bal_001(
    doc: FinancialDocument,
    val_bundle: ValidationBundle,
    context: Dict[str, Any],
    audit_run_id: str,
) -> AuditFinding:
    agg = context.get("aggregates") or AggregationEngine.compute_aggregates(doc)
    tol: Decimal = context.get("variance_tolerance", DEFAULT_VARIANCE_TOLERANCE)

    # Invoice-specific Subtotal, Tax & Grand Total Footing
    if doc.document_profile == DocumentProfile.INVOICE_OR_LEDGER and (
        doc.reported_subtotal is not None
        or doc.reported_tax_total is not None
        or doc.reported_grand_total is not None
        or doc.tax_rate_pct is not None
    ):
        line_items = [
            t for t in doc.transactions
            if not t.is_subtotal_row and (t.section or "").upper() != "TAX" and not t.is_blank_amount
        ]
        calc_subtotal = sum(
            (t.amount if t.amount is not None else (t.debit if t.debit is not None else ZERO_DECIMAL) for t in line_items),
            ZERO_DECIMAL,
        )
        calc_tax = (
            (calc_subtotal * doc.tax_rate_pct / Decimal("100")).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
            if doc.tax_rate_pct is not None
            else ZERO_DECIMAL
        )
        calc_grand_total = calc_subtotal + calc_tax

        inv_variances: Dict[str, Any] = {}
        inv_ev: List[Dict[str, Any]] = []
        if doc.reported_subtotal is not None:
            sub_v = calc_subtotal - doc.reported_subtotal
            inv_variances["subtotal_variance"] = format_money(sub_v, doc.currency)
            if abs(sub_v) > tol:
                inv_ev.append({"field": "reported_subtotal", "expected": format_money(calc_subtotal, doc.currency), "actual": format_money(doc.reported_subtotal, doc.currency), "variance": format_money(sub_v, doc.currency)})
        if doc.reported_tax_total is not None and doc.tax_rate_pct is not None:
            tax_v = calc_tax - doc.reported_tax_total
            inv_variances["tax_variance"] = format_money(tax_v, doc.currency)
            if abs(tax_v) > tol:
                inv_ev.append({"field": "reported_tax_total", "expected": format_money(calc_tax, doc.currency), "actual": format_money(doc.reported_tax_total, doc.currency), "variance": format_money(tax_v, doc.currency)})
        if doc.reported_grand_total is not None:
            gt_v = calc_grand_total - doc.reported_grand_total
            inv_variances["grand_total_variance"] = format_money(gt_v, doc.currency)
            if abs(gt_v) > tol:
                inv_ev.append({"field": "reported_grand_total", "expected": format_money(calc_grand_total, doc.currency), "actual": format_money(doc.reported_grand_total, doc.currency), "variance": format_money(gt_v, doc.currency)})

        inv_inputs = {
            "reported_subtotal": format_money(doc.reported_subtotal, doc.currency),
            "tax_rate_pct": str(doc.tax_rate_pct) if doc.tax_rate_pct is not None else None,
            "reported_tax_total": format_money(doc.reported_tax_total, doc.currency),
            "reported_grand_total": format_money(doc.reported_grand_total, doc.currency),
        }
        inv_calc = {
            "calc_subtotal": format_money(calc_subtotal, doc.currency),
            "calc_tax": format_money(calc_tax, doc.currency),
            "calc_grand_total": format_money(calc_grand_total, doc.currency),
            "line_item_count": len(line_items),
            "variances": inv_variances,
        }
        if inv_ev:
            return _make_finding(
                META_BAL_001,
                doc,
                audit_run_id,
                status=AuditStatus.FAIL,
                reason_code="INVOICE_FOOTING_MISMATCH",
                summary=f"Invoice footing failed ({len(inv_ev)} mismatch(es)): calc_subtotal={inv_calc['calc_subtotal']}, calc_tax={inv_calc['calc_tax']}, calc_grand_total={inv_calc['calc_grand_total']}.",
                expected_value=inv_calc,
                actual_value=inv_inputs,
                variance=inv_variances,
                calculation_inputs=inv_inputs,
                calculated_values=inv_calc,
                evidence_refs=inv_ev,
            )
        return _make_finding(
            META_BAL_001,
            doc,
            audit_run_id,
            status=AuditStatus.PASS,
            reason_code="INVOICE_FOOTING_MATCH",
            summary=f"Invoice subtotal ({inv_calc['calc_subtotal']}), tax ({inv_calc['calc_tax']}), and grand total ({inv_calc['calc_grand_total']}) reconciled.",
            expected_value=inv_calc,
            actual_value=inv_inputs,
            variance=inv_variances,
            calculation_inputs=inv_inputs,
            calculated_values=inv_calc,
        )

    total_credits: Decimal = agg["total_credits"]
    total_debits: Decimal = agg["total_debits"]
    txn_count: int = agg["transaction_count"]

    inputs = {
        "reported_total_credits": format_money(doc.reported_total_credits, doc.currency),
        "reported_total_debits": format_money(doc.reported_total_debits, doc.currency),
        "reported_transaction_count": doc.reported_transaction_count,
    }
    calculated = {
        "calculated_total_credits": format_money(total_credits, doc.currency),
        "calculated_total_debits": format_money(total_debits, doc.currency),
        "transaction_count": txn_count,
        "credit_transaction_count": agg["credit_transaction_count"],
        "debit_transaction_count": agg["debit_transaction_count"],
    }

    has_reported = (
        doc.reported_total_credits is not None
        or doc.reported_total_debits is not None
        or doc.reported_transaction_count is not None
    )
    if not has_reported:
        return _make_finding(
            META_BAL_001,
            doc,
            audit_run_id,
            status=AuditStatus.REVIEW,
            reason_code="NO_REPORTED_TOTALS_TO_VERIFY",
            summary=(
                f"Calculated Totals: Credits={calculated['calculated_total_credits']}, "
                f"Debits={calculated['calculated_total_debits']}, Count={txn_count}. "
                "No reported statement totals available for verification."
            ),
            calculation_inputs=inputs,
            calculated_values=calculated,
            limitations=["Totals were computed but cannot be verified because reported totals were not provided."],
        )

    mismatches: List[Dict[str, Any]] = []
    variances: Dict[str, Any] = {}

    def _var_dir(v: Decimal) -> str:
        if v > Decimal("0"):
            return "REPORTED_UNDERSTATED"
        if v < Decimal("0"):
            return "REPORTED_OVERSTATED"
        return "MATCH"

    if doc.reported_total_credits is not None:
        v = total_credits - doc.reported_total_credits
        variances["credits_variance"] = format_money(v, doc.currency)
        variances["credits_variance_direction"] = _var_dir(v)
        if abs(v) > tol:
            mismatches.append({
                "field": "reported_total_credits",
                "expected": calculated["calculated_total_credits"],
                "actual": inputs["reported_total_credits"],
                "variance": variances["credits_variance"],
                "variance_direction": variances["credits_variance_direction"],
            })
    if doc.reported_total_debits is not None:
        v = total_debits - doc.reported_total_debits
        variances["debits_variance"] = format_money(v, doc.currency)
        variances["debits_variance_direction"] = _var_dir(v)
        if abs(v) > tol:
            mismatches.append({
                "field": "reported_total_debits",
                "expected": calculated["calculated_total_debits"],
                "actual": inputs["reported_total_debits"],
                "variance": variances["debits_variance"],
                "variance_direction": variances["debits_variance_direction"],
            })
    if doc.reported_transaction_count is not None:
        v_cnt = txn_count - doc.reported_transaction_count
        variances["count_variance"] = v_cnt
        if v_cnt != 0:
            mismatches.append({"field": "reported_transaction_count", "expected": txn_count, "actual": doc.reported_transaction_count, "variance": v_cnt})

    calculated["variances"] = variances
    uncertain = val_bundle.extraction_status != ExtractionStatus.ACCEPTABLE

    if mismatches:
        return _make_finding(
            META_BAL_001,
            doc,
            audit_run_id,
            status=AuditStatus.REVIEW if uncertain else AuditStatus.FAIL,
            reason_code="TALLY_MISMATCH",
            summary=f"Detected {len(mismatches)} mismatch(es) between calculated aggregates and reported totals.",
            expected_value=calculated,
            actual_value=inputs,
            variance=variances,
            calculation_inputs=inputs,
            calculated_values=calculated,
            evidence_refs=mismatches,
            limitations=["Input uncertainty present alongside tally mismatch."] if uncertain else [],
        )

    if uncertain:
        return _make_finding(
            META_BAL_001,
            doc,
            audit_run_id,
            status=AuditStatus.REVIEW,
            reason_code="TALLY_MATCHED_BUT_INPUT_UNCERTAIN",
            summary="Calculated totals match reported totals, but extraction/data quality uncertainty requires review.",
            expected_value=calculated,
            actual_value=inputs,
            variance=variances,
            calculation_inputs=inputs,
            calculated_values=calculated,
            limitations=["Mathematically matched, but source extraction is uncertain."],
        )

    return _make_finding(
        META_BAL_001,
        doc,
        audit_run_id,
        status=AuditStatus.PASS,
        reason_code="TALLY_VERIFIED",
        summary=f"All reported totals verified: Credits={calculated['calculated_total_credits']}, Debits={calculated['calculated_total_debits']}.",
        expected_value=calculated,
        actual_value=inputs,
        variance=variances,
        calculation_inputs=inputs,
        calculated_values=calculated,
    )


META_BAL_002 = RuleMetadata(
    rule_id="BAL-002",
    rule_name="Closing Balance Reconciliation",
    category="ledger_integrity",
    version="1.0",
    severity="high",
    execution="deterministic",
    description="Verifies Opening Balance + Total Credits - Total Debits == Reported Closing Balance.",
)


def _rule_bal_002(
    doc: FinancialDocument,
    val_bundle: ValidationBundle,
    context: Dict[str, Any],
    audit_run_id: str,
) -> AuditFinding:
    if doc.document_profile in {
        DocumentProfile.INCOME_EXPENDITURE,
        DocumentProfile.TRIAL_BALANCE,
        DocumentProfile.INVOICE_OR_LEDGER,
    }:
        return _make_finding(
            META_BAL_002,
            doc,
            audit_run_id,
            status=AuditStatus.NOT_APPLICABLE,
            reason_code="NOT_APPLICABLE_FOR_PROFILE",
            summary=f"Closing bank balance reconciliation is not applicable for {doc.document_profile.value} documents.",
            limitations=[f"Document profile '{doc.document_profile.value}' does not carry bank opening/closing balances."],
        )

    tol: Decimal = context.get("variance_tolerance", DEFAULT_VARIANCE_TOLERANCE)
    rec = context.get("reconciliation") or ReconciliationEngine.reconcile(doc, tolerance=tol)
    fmt = rec["formatted"]

    if doc.opening_balance is None or doc.reported_closing_balance is None:
        missing = []
        if doc.opening_balance is None:
            missing.append("opening_balance")
        if doc.reported_closing_balance is None:
            missing.append("reported_closing_balance")
        return _make_finding(
            META_BAL_002,
            doc,
            audit_run_id,
            status=AuditStatus.REVIEW,
            reason_code="MISSING_BALANCE_INPUTS",
            summary=f"Cannot reconcile closing balance; missing {', '.join(missing)}.",
            calculation_inputs=fmt,
            calculated_values=fmt,
            limitations=[f"Missing required balance field(s): {', '.join(missing)}."],
        )

    uncertain = (
        val_bundle.extraction_status != ExtractionStatus.ACCEPTABLE
        or val_bundle.data_quality_status != DataQualityStatus.COMPLETE
    )
    variance: Decimal = rec["variance"]

    if abs(variance) > tol:
        return _make_finding(
            META_BAL_002,
            doc,
            audit_run_id,
            status=AuditStatus.FAIL if not uncertain else AuditStatus.REVIEW,
            reason_code="CLOSING_BALANCE_MISMATCH",
            summary=(
                f"Calculated closing balance ({fmt['expected_closing_balance']}) differs from "
                f"reported closing balance ({fmt['reported_closing_balance']}); variance = {fmt['variance']}."
            ),
            expected_value=fmt["expected_closing_balance"],
            actual_value=fmt["reported_closing_balance"],
            variance=fmt["variance"],
            calculation_inputs=fmt,
            calculated_values={**fmt, "formula": "opening_balance + total_credits - total_debits"},
            evidence_refs=[{"rule": "BAL-002", **fmt}],
            limitations=["Input data quality/extraction uncertainty is also present."] if uncertain else [],
        )

    if uncertain:
        return _make_finding(
            META_BAL_002,
            doc,
            audit_run_id,
            status=AuditStatus.REVIEW,
            reason_code="BALANCED_BUT_INPUT_UNCERTAIN",
            summary=(
                f"Closing balance reconciles mathematically ({fmt['expected_closing_balance']}), "
                "but uncertain/ambiguous extraction requires manual verification."
            ),
            expected_value=fmt["expected_closing_balance"],
            actual_value=fmt["reported_closing_balance"],
            variance=fmt["variance"],
            calculation_inputs=fmt,
            calculated_values={**fmt, "formula": "opening_balance + total_credits - total_debits"},
            limitations=["Mathematical match achieved on uncertain extracted inputs."],
        )

    return _make_finding(
        META_BAL_002,
        doc,
        audit_run_id,
        status=AuditStatus.PASS,
        reason_code="CLOSING_BALANCE_RECONCILED",
        summary=(
            f"Closing balance reconciled exactly: {fmt['opening_balance']} + {fmt['total_credits']} "
            f"- {fmt['total_debits']} = {fmt['reported_closing_balance']}."
        ),
        expected_value=fmt["expected_closing_balance"],
        actual_value=fmt["reported_closing_balance"],
        variance=fmt["variance"],
        calculation_inputs=fmt,
        calculated_values={**fmt, "formula": "opening_balance + total_credits - total_debits"},
    )


META_BAL_003 = RuleMetadata(
    rule_id="BAL-003",
    rule_name="Row-by-Row Running Balance Verification",
    category="ledger_integrity",
    version="1.0",
    severity="high",
    execution="deterministic",
    description="Validates Previous Balance + Credit - Debit == Running Balance for each row.",
)


def _rule_bal_003(
    doc: FinancialDocument,
    val_bundle: ValidationBundle,
    context: Dict[str, Any],
    audit_run_id: str,
) -> AuditFinding:
    tol: Decimal = context.get("variance_tolerance", DEFAULT_VARIANCE_TOLERANCE)
    rb = BalanceEngine.verify_running_balances(doc, tolerance=tol)

    if not rb["applicable"]:
        return _make_finding(
            META_BAL_003,
            doc,
            audit_run_id,
            status=AuditStatus.NOT_RUN,
            reason_code="NO_RUNNING_BALANCES_AVAILABLE",
            summary="No transactions contain reported running balances; rule not run.",
            calculated_values=rb,
            limitations=["Running balance column absent from source document."],
        )

    uncertain = (
        bool(rb["unanchored_rows"] or rb["missing_amount_rows"])
        or val_bundle.extraction_status != ExtractionStatus.ACCEPTABLE
    )

    if rb["mismatch_count"] > 0:
        first = rb["mismatches"][0]
        return _make_finding(
            META_BAL_003,
            doc,
            audit_run_id,
            status=AuditStatus.REVIEW if uncertain else AuditStatus.FAIL,
            reason_code="RUNNING_BALANCE_MISMATCH",
            summary=(
                f"Found {rb['mismatch_count']} running balance mismatch(es) across {rb['checked_count']} rows. "
                f"First break at {first['transaction_id']} (expected {first['expected_balance']}, "
                f"reported {first['reported_balance']}, variance {first['variance']})."
            ),
            expected_value=first["expected_balance"],
            actual_value=first["reported_balance"],
            variance=first["variance"],
            calculated_values=rb,
            evidence_refs=rb["mismatches"],
            limitations=["Input uncertainty present alongside running balance mismatch."] if uncertain else [],
        )

    if uncertain:
        return _make_finding(
            META_BAL_003,
            doc,
            audit_run_id,
            status=AuditStatus.REVIEW,
            reason_code="RUNNING_BALANCE_UNCERTAIN_INPUTS",
            summary=f"Checked {rb['checked_count']} running balance(s) with 0 breaks, but input uncertainty requires review.",
            calculated_values=rb,
            evidence_refs=rb["unanchored_rows"] + rb["missing_amount_rows"],
            limitations=["Missing opening anchor, missing amounts, or low OCR confidence."],
        )

    return _make_finding(
        META_BAL_003,
        doc,
        audit_run_id,
        status=AuditStatus.PASS,
        reason_code="RUNNING_BALANCES_VERIFIED",
        summary=f"All {rb['checked_count']} running balance(s) reconciled exactly.",
        expected_value="0 mismatches",
        actual_value="0 mismatches",
        variance=format_money(ZERO_DECIMAL, doc.currency),
        calculated_values=rb,
    )


META_DUP_001 = RuleMetadata(
    rule_id="DUP-001",
    rule_name="Exact & Potential Duplicate Detection",
    category="fraud_and_anomaly",
    version="1.0",
    severity="medium",
    execution="deterministic",
    description="Separates exact duplicate postings from potential duplicate candidates without assuming fraud.",
)


def _rule_dup_001(
    doc: FinancialDocument,
    val_bundle: ValidationBundle,
    context: Dict[str, Any],
    audit_run_id: str,
) -> AuditFinding:
    dup = DuplicateDetectionEngine.detect(doc)
    ev = dup["exact_duplicates"] + dup["reference_collisions"] + dup["potential_duplicates"]

    if dup["exact_duplicate_groups"] > 0:
        return _make_finding(
            META_DUP_001,
            doc,
            audit_run_id,
            status=AuditStatus.FAIL,
            reason_code="EXACT_DUPLICATE_DETECTED",
            summary=(
                f"Detected {dup['exact_duplicate_groups']} exact duplicate group(s) and "
                f"{dup['potential_duplicate_groups']} potential duplicate candidate(s)."
            ),
            expected_value="0 exact duplicates",
            actual_value=f"{dup['exact_duplicate_groups']} exact duplicate group(s)",
            calculated_values=dup,
            evidence_refs=ev,
            limitations=["Human confirmation required before treating duplicate entries as posting errors or fraud."],
        )

    if dup["reference_collision_groups"] > 0 or dup["potential_duplicate_groups"] > 0:
        return _make_finding(
            META_DUP_001,
            doc,
            audit_run_id,
            status=AuditStatus.REVIEW,
            reason_code="POTENTIAL_DUPLICATES_FOR_REVIEW",
            summary=(
                f"Found {dup['potential_duplicate_groups']} potential duplicate candidate(s) and "
                f"{dup['reference_collision_groups']} reference collision(s) requiring review."
            ),
            expected_value="0 duplicate groups",
            actual_value=f"{dup['potential_duplicate_groups'] + dup['reference_collision_groups']} group(s)",
            calculated_values=dup,
            evidence_refs=ev,
            limitations=["Matching amounts/dates alone do not prove duplication."],
        )

    return _make_finding(
        META_DUP_001,
        doc,
        audit_run_id,
        status=AuditStatus.PASS,
        reason_code="NO_DUPLICATES_FOUND",
        summary=f"No exact or potential duplicate transactions found across {len(doc.transactions)} rows.",
        expected_value="0 duplicate groups",
        actual_value="0 duplicate groups",
        calculated_values=dup,
    )


META_MIS_001 = RuleMetadata(
    rule_id="MIS-001",
    rule_name="Missing Entry Detection (Explicit Baseline)",
    category="completeness",
    version="1.0",
    severity="medium",
    execution="deterministic",
    description="Detects missing entries only against an explicit expected reference list or comparison statement.",
)


def _rule_mis_001(
    doc: FinancialDocument,
    val_bundle: ValidationBundle,
    context: Dict[str, Any],
    audit_run_id: str,
) -> AuditFinding:
    comp_doc: Optional[FinancialDocument] = context.get("comparison_document")
    exp_refs: Optional[List[str]] = context.get("expected_references")
    res = TransactionMatchingEngine.detect_missing_entries(
        doc, expected_references=exp_refs, comparison_doc=comp_doc
    )

    if not res["applicable"]:
        return _make_finding(
            META_MIS_001,
            doc,
            audit_run_id,
            status=AuditStatus.NOT_RUN,
            reason_code="NO_BASELINE_PROVIDED",
            summary="No expected_references or comparison document provided; missing-entry rule not run.",
            calculated_values=res,
            limitations=["Numeric reference gaps alone do not prove missing transactions."],
        )

    missing_all = res["missing_from_expected"] + res["missing_from_comparison"]
    ambig = res["ambiguous_unreferenced"]

    if missing_all and ambig:
        return _make_finding(
            META_MIS_001,
            doc,
            audit_run_id,
            status=AuditStatus.REVIEW,
            reason_code="MISSING_AND_AMBIGUOUS_ENTRIES",
            summary=f"Detected {len(missing_all)} missing entry(ies) plus {len(ambig)} unreferenced baseline row(s).",
            calculated_values=res,
            evidence_refs=missing_all + ambig,
        )

    if missing_all:
        return _make_finding(
            META_MIS_001,
            doc,
            audit_run_id,
            status=AuditStatus.FAIL,
            reason_code="MISSING_ENTRIES_DETECTED",
            summary=f"Detected {len(missing_all)} expected entry(ies) missing from {doc.document_id}.",
            expected_value="0 missing entries",
            actual_value=f"{len(missing_all)} missing",
            calculated_values=res,
            evidence_refs=missing_all,
        )

    if ambig:
        return _make_finding(
            META_MIS_001,
            doc,
            audit_run_id,
            status=AuditStatus.REVIEW,
            reason_code="AMBIGUOUS_BASELINE_ENTRIES",
            summary=f"{len(ambig)} baseline transaction(s) lack references and require manual review.",
            calculated_values=res,
            evidence_refs=ambig,
        )

    return _make_finding(
        META_MIS_001,
        doc,
        audit_run_id,
        status=AuditStatus.PASS,
        reason_code="NO_MISSING_ENTRIES",
        summary="All expected baseline entries are present.",
        expected_value="0 missing entries",
        actual_value="0 missing entries",
        calculated_values=res,
    )


META_CMP_001 = RuleMetadata(
    rule_id="CMP-001",
    rule_name="Cross-Document Statement Comparison",
    category="reconciliation",
    version="1.0",
    severity="high",
    execution="deterministic",
    description="Matches transactions across two documents by reference, date, direction, and Decimal amount.",
)


def _rule_cmp_001(
    doc: FinancialDocument,
    val_bundle: ValidationBundle,
    context: Dict[str, Any],
    audit_run_id: str,
) -> AuditFinding:
    comp_doc: Optional[FinancialDocument] = context.get("comparison_document")
    if comp_doc is None:
        return _make_finding(
            META_CMP_001,
            doc,
            audit_run_id,
            status=AuditStatus.NOT_RUN,
            reason_code="NO_COMPARISON_DOCUMENT",
            summary="No comparison document supplied; cross-document comparison not run.",
            limitations=["Supply a second document to run CMP-001."],
        )

    cmp_res = TransactionMatchingEngine.compare_documents(doc, comp_doc)
    ev = cmp_res["conflicting"] + cmp_res["unmatched_left"] + cmp_res["unmatched_right"] + cmp_res["ambiguous"]

    if not cmp_res["currency_match"]:
        return _make_finding(
            META_CMP_001,
            doc,
            audit_run_id,
            status=AuditStatus.REVIEW,
            reason_code="COMPARISON_CURRENCY_MISMATCH",
            summary=f"Currency mismatch: {doc.currency} vs {comp_doc.currency}; manual review required.",
            calculated_values=cmp_res,
            evidence_refs=ev,
            limitations=["Cross-currency comparison requires explicit FX conversion rates."],
        )

    if cmp_res["ambiguous_count"] > 0:
        return _make_finding(
            META_CMP_001,
            doc,
            audit_run_id,
            status=AuditStatus.REVIEW,
            reason_code="COMPARISON_AMBIGUOUS_MATCHES",
            summary=(
                f"Comparison found {cmp_res['matched_count']} matched, {cmp_res['conflicting_count']} conflicting, "
                f"{cmp_res['unmatched_left_count'] + cmp_res['unmatched_right_count']} unmatched, and "
                f"{cmp_res['ambiguous_count']} ambiguous record(s)."
            ),
            calculated_values=cmp_res,
            evidence_refs=ev,
        )

    if cmp_res["conflicting_count"] > 0 or cmp_res["unmatched_left_count"] > 0 or cmp_res["unmatched_right_count"] > 0:
        return _make_finding(
            META_CMP_001,
            doc,
            audit_run_id,
            status=AuditStatus.FAIL,
            reason_code="COMPARISON_DISCREPANCY",
            summary=(
                f"Comparison discrepancies: {cmp_res['matched_count']} matched, "
                f"{cmp_res['conflicting_count']} conflicting, "
                f"{cmp_res['unmatched_left_count']} unmatched in left, "
                f"{cmp_res['unmatched_right_count']} unmatched in right."
            ),
            expected_value="100% matched",
            actual_value=f"{cmp_res['matched_count']} matched",
            calculated_values=cmp_res,
            evidence_refs=ev,
        )

    return _make_finding(
        META_CMP_001,
        doc,
        audit_run_id,
        status=AuditStatus.PASS,
        reason_code="DOCUMENTS_MATCHED",
        summary=f"All {cmp_res['matched_count']} transaction(s) matched between {doc.document_id} and {comp_doc.document_id}.",
        expected_value=f"{cmp_res['matched_count']} matched",
        actual_value=f"{cmp_res['matched_count']} matched",
        calculated_values=cmp_res,
    )


META_RUN_001 = RuleMetadata(
    rule_id="RUN-001",
    rule_name="Running Balance Continuity",
    category="ledger_integrity",
    version="1.0",
    severity="high",
    execution="deterministic",
    description="Validates Previous Balance + Credit - Debit == Running Balance on every row.",
)

META_SUB_001 = RuleMetadata(
    rule_id="SUB-001",
    rule_name="Subtotal & Double-Count Guard",
    category="ledger_integrity",
    version="1.0",
    severity="medium",
    execution="deterministic",
    description="Detects Subtotal/Carried-Forward rows and ensures they are excluded from BAL-001 sums.",
)


def _rule_sub_001(
    doc: FinancialDocument,
    val_bundle: ValidationBundle,
    context: Dict[str, Any],
    audit_run_id: str,
) -> AuditFinding:
    subs = [
        {"row_uid": t.row_uid or t.transaction_id, "description": t.description}
        for t in doc.transactions
        if t.is_subtotal_row
    ]
    return _make_finding(
        META_SUB_001,
        doc,
        audit_run_id,
        status=AuditStatus.PASS,
        reason_code="SUBTOTAL_ROWS_EXCLUDED" if subs else "NO_SUBTOTAL_ROWS",
        summary=(
            f"Excluded {len(subs)} subtotal/total row(s) from aggregation sums."
            if subs
            else "No subtotal or carried-forward rows detected."
        ),
        calculated_values={"excluded_subtotal_count": len(subs), "excluded_rows": subs},
        evidence_refs=subs,
    )


META_CON_001 = RuleMetadata(
    rule_id="CON-001",
    rule_name="Pass-Through / Contra-Entry Detection",
    category="analytics",
    version="1.0",
    severity="low",
    execution="deterministic",
    description="Detects matching pass-through contra entries across Income and Expenditure sides.",
)


def _rule_con_001(
    doc: FinancialDocument,
    val_bundle: ValidationBundle,
    context: Dict[str, Any],
    audit_run_id: str,
) -> AuditFinding:
    if doc.document_profile not in {DocumentProfile.INCOME_EXPENDITURE, DocumentProfile.RECEIPTS_PAYMENTS}:
        return _make_finding(
            META_CON_001,
            doc,
            audit_run_id,
            status=AuditStatus.NOT_APPLICABLE,
            reason_code="NOT_APPLICABLE_FOR_PROFILE",
            summary=f"Contra-entry analysis is not applicable for {doc.document_profile.value}.",
        )

    from domain_audit.income_expenditure import analyze_income_expenditure

    ie = analyze_income_expenditure(doc)
    contra = ie["contra_and_operating_ratios"]
    return _make_finding(
        META_CON_001,
        doc,
        audit_run_id,
        status=AuditStatus.PASS,
        reason_code="CONTRA_ENTRIES_ANALYZED" if contra["contra_entries"] else "NO_CONTRA_ENTRIES",
        summary=(
            f"Identified {len(contra['contra_entries'])} pass-through contra entry(ies) totaling {contra['contra_total']}; "
            f"non-contra inflows={contra['adjusted_non_salary_inflows']}, outflows={contra['adjusted_non_salary_outflows']}."
        ),
        calculated_values=contra,
    )


META_INV_001 = RuleMetadata(
    rule_id="INV-001",
    rule_name="Invoice Line-Item Extension Verification (Qty * Rate = Amount)",
    category="ledger_integrity",
    version="1.0",
    severity="high",
    execution="deterministic",
    description="Verifies quantity * unit_rate == amount in exact Decimal for every invoice line item.",
)


def _rule_inv_001(
    doc: FinancialDocument,
    val_bundle: ValidationBundle,
    context: Dict[str, Any],
    audit_run_id: str,
) -> AuditFinding:
    if doc.document_profile != DocumentProfile.INVOICE_OR_LEDGER:
        return _make_finding(
            META_INV_001,
            doc,
            audit_run_id,
            status=AuditStatus.NOT_APPLICABLE,
            reason_code="NOT_APPLICABLE_FOR_PROFILE",
            summary=f"Invoice line-item extension check is not applicable for {doc.document_profile.value} documents.",
        )

    tol: Decimal = context.get("variance_tolerance", DEFAULT_VARIANCE_TOLERANCE)
    checked = 0
    mismatches: List[Dict[str, Any]] = []
    for t in doc.transactions:
        if t.is_subtotal_row or (t.section or "").upper() == "TAX":
            continue
        if t.quantity is None or t.unit_rate is None:
            continue
        checked += 1
        expected = (t.quantity * t.unit_rate).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        actual = t.amount if t.amount is not None else (t.debit if t.debit is not None else ZERO_DECIMAL)
        diff = actual - expected
        if abs(diff) > tol:
            mismatches.append({
                "row_uid": t.row_uid or t.transaction_id,
                "description": t.description,
                "quantity": str(t.quantity),
                "unit_rate": format_money(t.unit_rate, doc.currency),
                "expected_amount": format_money(expected, doc.currency),
                "actual_amount": format_money(actual, doc.currency),
                "variance": format_money(diff, doc.currency),
            })

    if checked == 0:
        return _make_finding(
            META_INV_001,
            doc,
            audit_run_id,
            status=AuditStatus.NOT_RUN,
            reason_code="NO_QTY_RATE_COLUMNS",
            summary="No invoice line items carry both quantity and unit_rate; INV-001 not run.",
        )
    if mismatches:
        return _make_finding(
            META_INV_001,
            doc,
            audit_run_id,
            status=AuditStatus.FAIL,
            reason_code="LINE_EXTENSION_MISMATCH",
            summary=f"{len(mismatches)} of {checked} invoice line item(s) failed qty * unit_rate == amount.",
            expected_value="0 mismatches",
            actual_value=f"{len(mismatches)} mismatches",
            calculated_values={"checked_count": checked, "mismatch_count": len(mismatches), "mismatches": mismatches},
            evidence_refs=mismatches,
        )
    return _make_finding(
        META_INV_001,
        doc,
        audit_run_id,
        status=AuditStatus.PASS,
        reason_code="LINE_EXTENSIONS_MATCH",
        summary=f"All {checked} invoice line item(s) passed qty * unit_rate == amount.",
        expected_value="0 mismatches",
        actual_value="0 mismatches",
        calculated_values={"checked_count": checked, "mismatch_count": 0},
    )


class RuleRegistry:
    """Registry of versioned deterministic BFSI audit rules."""

    def __init__(self) -> None:
        self._rules: Dict[str, AuditRule] = {}

    def register(self, metadata: RuleMetadata, func: RuleFunc) -> None:
        self._rules[metadata.rule_id] = AuditRule(metadata=metadata, func=func)

    def get(self, rule_id: str) -> AuditRule:
        if rule_id not in self._rules:
            raise KeyError(f"Unknown rule_id '{rule_id}'. Available: {sorted(self._rules.keys())}")
        return self._rules[rule_id]

    def list_metadata(self) -> List[RuleMetadata]:
        return [r.metadata for r in self._rules.values()]

    @classmethod
    def create_default(cls) -> "RuleRegistry":
        reg = cls()
        reg.register(META_QUAL_001, _rule_qual_001)
        reg.register(META_BAL_001, _rule_bal_001)
        reg.register(META_BAL_002, _rule_bal_002)
        reg.register(META_BAL_003, _rule_bal_003)
        reg.register(META_RUN_001, lambda d, v, c, r: _make_finding(META_RUN_001, d, r, **_rule_bal_003(d, v, c, r).model_dump(include={"status", "reason_code", "summary", "expected_value", "actual_value", "variance", "calculation_inputs", "calculated_values", "evidence_refs", "limitations"})))
        reg.register(META_SUB_001, _rule_sub_001)
        reg.register(META_CON_001, _rule_con_001)
        reg.register(META_INV_001, _rule_inv_001)
        reg.register(META_DUP_001, _rule_dup_001)
        reg.register(META_MIS_001, _rule_mis_001)
        reg.register(META_CMP_001, _rule_cmp_001)
        return reg
