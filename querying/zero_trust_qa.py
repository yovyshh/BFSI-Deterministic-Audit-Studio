"""
Zero-Trust 4-Stage Fail-Closed Q&A Pipeline.

Stage 1: Feasibility Classifier & Typed Calculation Planner (json_schema, temp=0.0)
Stage 2: Deterministic Plan Pre-Validator (max 1 repair) & Python Decimal Executor
Stage 3: Deterministic Data Block + Placeholder-Bound Narrative Synthesis
Stage 4: Post-Generation Verification Gate (Numeric Grounding, Equation Verifier,
         Verdict Consistency) + Fail-Closed Deterministic Fallback + qa_audit_logs
"""

from __future__ import annotations

import json
import re
import uuid
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Literal, Optional, Set, Tuple

from pydantic import BaseModel, Field

from computation.duplicate_detection import DuplicateDetectionEngine
from querying.policy_and_units import (
    AuditPolicyContext,
    FinancialQuantity,
    UnitMismatchError,
    detect_document_scale,
    extract_policy_context,
)
from querying.symbolic_sandbox import (
    SandboxSecurityError,
    execute_pal_code,
    execute_readonly_sql,
    minor_to_decimal,
    validate_pal_ast,
    validate_sql_text,
)
from schemas.document import AuditStatus, DocumentProfile, ExtractionStatus, FinancialDocument
from schemas.money import format_money
from schemas.normalizer import normalize_numeric_string
from storage.audit_repository import AuditRepository
from storage.database import DatabaseManager
from storage.document_repository import DocumentRepository
from storage.financial_repository import FinancialRepository

Q2 = Decimal("0.01")
HUNDRED = Decimal("100")

ALLOWED_SUMMARY_KEYS: Set[str] = {
    "opening_balance",
    "reported_closing_balance",
    "calculated_closing_balance",
    "closing_balance_variance",
    "reported_total_credits",
    "reported_total_debits",
    "total_credits",
    "total_debits",
    "net_movement",
    "calculated_net_movement",
    "reported_net_movement_implied",
    "net_movement_distortion",
    "non_contra_income",
    "non_contra_expenditure",
    "gross_volume",
    "transaction_count",
    "credit_transaction_count",
    "debit_transaction_count",
    "zero_value_transaction_count",
    "missing_amount_transaction_count",
    "excess_duplicate_debits_total",
    "excess_duplicate_credits_total",
    "adjusted_total_debits",
    "adjusted_total_credits",
    "adjusted_closing_balance_after_duplicate_reversal",
    "reported_subtotal",
    "tax_rate_pct",
    "reported_tax_total",
    "reported_grand_total",
    "calc_subtotal",
    "calc_tax",
    "calc_grand_total",
    "adjusted_subtotal",
    "adjusted_tax",
    "adjusted_grand_total",
    "total_overbilling",
}

_COUNT_SUMMARY_KEYS: Set[str] = {
    "transaction_count",
    "credit_transaction_count",
    "debit_transaction_count",
    "zero_value_transaction_count",
    "missing_amount_transaction_count",
}
_PCT_SUMMARY_KEYS: Set[str] = {"tax_rate_pct"}


def _summary_metric_unit(key: str) -> str:
    if key in _COUNT_SUMMARY_KEYS:
        return "COUNT"
    if key in _PCT_SUMMARY_KEYS:
        return "PCT"
    return "CURRENCY"


def check_extraction_gate(
    doc: FinancialDocument,
    findings: Optional[List[Dict[str, Any]]] = None,
) -> Optional[List[str]]:
    """
    Fail-closed gate: withhold Q&A numeric computations when extraction itself is INVALID
    or when a multi-row schedule extracted zero numeric amounts.
    """
    reasons: List[str] = []
    if doc.extraction_status == ExtractionStatus.INVALID:
        reasons.append(
            "EXTRACTION_INVALID: Document extraction failed quality checks (unparseable or missing payload); "
            "numeric calculations are withheld."
        )
    else:
        for f in (findings or []):
            if f.get("rule_id") == "QUAL-001" and "Extraction=INVALID" in str(f.get("summary") or ""):
                reasons.append(f"EXTRACTION_INVALID: {f.get('summary')}")
                break

    if not reasons and len(doc.transactions) >= 3:
        non_sub = [t for t in doc.transactions if not t.is_subtotal_row]
        has_any_num = any(_row_numeric_amount(t) is not None for t in non_sub)
        if non_sub and not has_any_num:
            reasons.append(
                "EXTRACTION_INVALID: Extracted table rows contain no parseable numeric amounts; "
                "re-upload a clearer image or verify OCR extraction."
            )
    return reasons or None


SemanticKind = Literal[
    "SUBSET_TOTAL",
    "ROW_COUNT",
    "ROW_AMOUNT",
    "RATIO_PCT",
    "FOOTING_VARIANCE",
    "BALANCE_TOTAL",
    "NET_MOVEMENT",
    "COUNT_DELTA",
    "DELTA_METRIC",
    "POLICY_COMPUTED",
]

_SUMMARY_SEMANTIC_KIND: Dict[str, SemanticKind] = {
    "closing_balance_variance": "FOOTING_VARIANCE",
    "net_movement_distortion": "FOOTING_VARIANCE",
    "total_overbilling": "FOOTING_VARIANCE",
    "net_movement": "NET_MOVEMENT",
    "calculated_net_movement": "NET_MOVEMENT",
    "reported_net_movement_implied": "NET_MOVEMENT",
    "tax_rate_pct": "RATIO_PCT",
}


def _summary_semantic_kind(key: str) -> SemanticKind:
    if key in _COUNT_SUMMARY_KEYS:
        return "ROW_COUNT"
    return _SUMMARY_SEMANTIC_KIND.get(key, "BALANCE_TOTAL")


class PlanStep(BaseModel):
    step_id: str
    op: Literal[
        "select_rows",
        "select_duplicate_excess_rows",
        "reverse_duplicate_impact",
        "sum_rows",
        "count_rows",
        "get_row_amount",
        "get_summary_metric",
        "subtract",
        "add",
        "ratio_pct",
        "group_sum",
        "find_exact_matches",
        "sql_query",
        "pal_compute",
    ]
    args: Dict[str, Any] = Field(default_factory=dict)


class ZeroTrustQueryPlan(BaseModel):
    feasibility: Literal["ANSWERABLE", "PARTIALLY_ANSWERABLE", "NOT_IN_EVIDENCE", "FALSE_PREMISE"]
    missing_evidence: List[str] = Field(default_factory=list)
    false_premise_notes: List[str] = Field(default_factory=list)
    steps: List[PlanStep] = Field(default_factory=list)


class VerifiedMetric(BaseModel):
    token: str  # e.g. M1, M2
    step_id: str
    value: str
    formatted: str
    formula: str
    source_row_uids: List[str] = Field(default_factory=list)
    semantic_kind: SemanticKind = "BALANCE_TOTAL"
    unit_kind: str = "CURRENCY"
    scale_exp: int = 0


class VerifiedExecutionBundle(BaseModel):
    document_id: str
    document_profile: str
    feasibility: str
    missing_evidence: List[str] = Field(default_factory=list)
    false_premise_notes: List[str] = Field(default_factory=list)
    metrics: List[VerifiedMetric] = Field(default_factory=list)
    evidence_rows: List[Dict[str, Any]] = Field(default_factory=list)
    source_row_uids: List[str] = Field(default_factory=list)
    policy_parameters: List[Dict[str, Any]] = Field(default_factory=list)
    document_scale_label: str = "raw"


class AuditClaim(BaseModel):
    metric_token: str
    claim_category: SemanticKind
    statement: str


class AuditClaimsResponse(BaseModel):
    claims: List[AuditClaim] = Field(default_factory=list)
    conclusion: str = ""


# ---------------------------------------------------------------------------
# Stage 2: Pre-Validator & Pure Decimal Executor
# ---------------------------------------------------------------------------

_ROW_REF_RE = re.compile(r"\b(income|expenditure|receipt|payment)\s*(?:item\s*)?#?\s*(\d+)\b", flags=re.IGNORECASE)
_DUP_REVERSAL_RE = re.compile(
    r"(?:\b(?:reverse|revers\w+|remove|deduplicat\w+|exclud\w+)\b.{0,40}\bduplicate\b|\bduplicate\b.{0,40}\b(?:reverse|revers\w+|remove|deduplicat\w+|exclud\w+)\b)",
    flags=re.IGNORECASE,
)


def _parse_opt_decimal(val: Any) -> Optional[Decimal]:
    if val is None or val == "":
        return None
    cleaned, _ = normalize_numeric_string(str(val))
    if not cleaned:
        return None
    return Decimal(cleaned)


def _compute_dedup_summary_metrics(
    doc: FinancialDocument,
    summary: Dict[str, Any],
    dup_info: Dict[str, Any],
) -> Dict[str, Optional[str]]:
    """Deterministically compute deduplicated totals and closing balance using accounting sign laws."""
    excess_dr = Decimal(str(dup_info.get("excess_duplicate_debits_total") or "0.00"))
    excess_cr = Decimal(str(dup_info.get("excess_duplicate_credits_total") or "0.00"))
    calc_dr = Decimal(str(summary.get("total_debits") or "0.00"))
    calc_cr = Decimal(str(summary.get("total_credits") or "0.00"))
    adj_dr = format_money(calc_dr - excess_dr, doc.currency) or "0.00"
    adj_cr = format_money(calc_cr - excess_cr, doc.currency) or "0.00"

    raw_cb = summary.get("calculated_closing_balance")
    adj_cb: Optional[str] = None
    if raw_cb is not None:
        calc_cb = Decimal(str(raw_cb))
        # Reversing excess DEBIT adds cash; reversing excess CREDIT subtracts cash
        adj_cb = format_money(calc_cb + excess_dr - excess_cr, doc.currency)

    out: Dict[str, Optional[str]] = {
        "excess_duplicate_debits_total": format_money(excess_dr, doc.currency) or "0.00",
        "excess_duplicate_credits_total": format_money(excess_cr, doc.currency) or "0.00",
        "adjusted_total_debits": adj_dr,
        "adjusted_total_credits": adj_cr,
        "adjusted_closing_balance_after_duplicate_reversal": adj_cb,
    }

    if doc.document_profile == DocumentProfile.INVOICE_OR_LEDGER:
        calc_sub = calc_dr
        tax_rate = doc.tax_rate_pct
        calc_tax = (
            (calc_sub * tax_rate / HUNDRED).quantize(Q2, rounding=ROUND_HALF_UP)
            if tax_rate is not None
            else Decimal("0.00")
        )
        calc_gt = calc_sub + calc_tax
        adj_sub = calc_sub - excess_dr
        adj_tax = (
            (adj_sub * tax_rate / HUNDRED).quantize(Q2, rounding=ROUND_HALF_UP)
            if tax_rate is not None
            else Decimal("0.00")
        )
        adj_gt = adj_sub + adj_tax
        overbilling = (doc.reported_grand_total - adj_gt) if doc.reported_grand_total is not None else None
        out.update({
            "reported_subtotal": format_money(doc.reported_subtotal, doc.currency),
            "tax_rate_pct": str(tax_rate) if tax_rate is not None else None,
            "reported_tax_total": format_money(doc.reported_tax_total, doc.currency),
            "reported_grand_total": format_money(doc.reported_grand_total, doc.currency),
            "calc_subtotal": format_money(calc_sub, doc.currency),
            "calc_tax": format_money(calc_tax, doc.currency),
            "calc_grand_total": format_money(calc_gt, doc.currency),
            "adjusted_subtotal": format_money(adj_sub, doc.currency),
            "adjusted_tax": format_money(adj_tax, doc.currency),
            "adjusted_grand_total": format_money(adj_gt, doc.currency),
            "total_overbilling": format_money(overbilling, doc.currency) if overbilling is not None else None,
        })

    return out


def validate_query_plan(
    plan: ZeroTrustQueryPlan,
    doc: FinancialDocument,
    summary: Dict[str, Any],
    question: str = "",
) -> List[str]:
    """Validate plan references and row-binding deterministically before execution."""
    errors: List[str] = []
    valid_uids = {t.row_uid or t.transaction_id for t in doc.transactions}
    subtotal_uids = {t.row_uid or t.transaction_id for t in doc.transactions if t.is_subtotal_row}
    defined_steps: Set[str] = set()
    step_ops: Dict[str, str] = {}
    step_units: Dict[str, str] = {}
    row_list_ops = {"select_rows", "select_duplicate_excess_rows", "find_exact_matches"}

    # Row-Reference Binding Guard: explicit section + sl_no in question must not be substituted with grand totals
    explicit_row_refs = _ROW_REF_RE.findall(question or "")
    has_row_selection = any(
        s.op in {"get_row_amount", "select_rows"} for s in plan.steps
    )
    grand_total_keys = {"total_credits", "total_debits", "calculated_total_income", "calculated_total_expenditure"}
    uses_grand_total = any(
        s.op == "get_summary_metric" and str((s.args or {}).get("metric_key") or "") in grand_total_keys
        for s in plan.steps
    )
    if explicit_row_refs and uses_grand_total and not has_row_selection:
        refs_str = ", ".join(f"{sec} #{num}" for sec, num in explicit_row_refs)
        errors.append(
            f"ROW_BINDING_VIOLATION: Question explicitly references {refs_str}; cannot substitute a grand total summary metric without selecting the matching row(s)."
        )

    for step in plan.steps:
        args = step.args or {}
        if step.op == "get_row_amount":
            uid = str(args.get("row_uid") or "")
            if uid not in valid_uids:
                errors.append(f"Step '{step.step_id}': unknown row_uid '{uid}'.")
            if uid in subtotal_uids:
                errors.append(f"Step '{step.step_id}': row_uid '{uid}' is a subtotal row.")
        elif step.op == "select_rows":
            req_uids = args.get("row_uids") or []
            allow_subtotals = bool(args.get("include_subtotals", False))
            for uid in req_uids:
                if uid not in valid_uids:
                    errors.append(f"Step '{step.step_id}': unknown row_uid '{uid}'.")
                if uid in subtotal_uids and not allow_subtotals:
                    errors.append(f"Step '{step.step_id}': subtotal row '{uid}' cannot be selected.")
            if req_uids and not [u for u in req_uids if u in valid_uids]:
                errors.append(f"Step '{step.step_id}': explicit row_uids matched 0 rows.")
            if bool(args.get("only_blanks", False)) and bool(args.get("only_explicit_zeros", False)):
                errors.append(f"Step '{step.step_id}': only_blanks and only_explicit_zeros cannot both be true.")
            for b_key in ("min_amount", "max_amount", "strict_gt", "strict_lt"):
                if args.get(b_key) is not None:
                    try:
                        _parse_opt_decimal(args.get(b_key))
                    except (InvalidOperation, ValueError):
                        errors.append(f"Step '{step.step_id}': invalid Decimal for '{b_key}': {args.get(b_key)!r}.")
        elif step.op == "get_summary_metric":
            key = str(args.get("metric_key") or "")
            if key not in ALLOWED_SUMMARY_KEYS:
                errors.append(f"Step '{step.step_id}': unknown summary metric_key '{key}'.")
        elif step.op == "sql_query":
            sql_text = str(args.get("sql") or "")
            try:
                validate_sql_text(sql_text)
            except SandboxSecurityError as exc:
                errors.append(f"SQL_SANDBOX_ERROR in step '{step.step_id}': {exc}")
        elif step.op == "pal_compute":
            code_text = str(args.get("code") or "")
            step_ref = args.get("step_ref")
            if step_ref is not None and str(step_ref) not in defined_steps:
                errors.append(f"Step '{step.step_id}': unknown step_ref '{step_ref}'.")
            try:
                validate_pal_ast(code_text)
            except SandboxSecurityError as exc:
                errors.append(f"PAL_SANDBOX_ERROR in step '{step.step_id}': {exc}")
        elif step.op in {"sum_rows", "count_rows", "group_sum"}:
            ref = str(args.get("step_ref") or "")
            if ref not in defined_steps:
                errors.append(f"Step '{step.step_id}': unknown step_ref '{ref}'.")
            elif step_ops.get(ref) not in row_list_ops:
                errors.append(f"Step '{step.step_id}': '{ref}' is not a row-selection step.")
        elif step.op in {"subtract", "add", "ratio_pct"}:
            lref = str(args.get("left_ref") or args.get("numerator_ref") or "")
            rref = str(args.get("right_ref") or args.get("denominator_ref") or "")
            if lref not in defined_steps:
                errors.append(f"Step '{step.step_id}': unknown left_ref '{lref}'.")
            elif step_ops.get(lref) in row_list_ops or step_ops.get(lref) == "group_sum":
                errors.append(f"Step '{step.step_id}': '{lref}' is a row list (from {step_ops.get(lref)}); wrap it in sum_rows/count_rows before '{step.op}'.")
            if rref not in defined_steps:
                errors.append(f"Step '{step.step_id}': unknown right_ref '{rref}'.")
            elif step_ops.get(rref) in row_list_ops or step_ops.get(rref) == "group_sum":
                errors.append(f"Step '{step.step_id}': '{rref}' is a row list (from {step_ops.get(rref)}); wrap it in sum_rows/count_rows before '{step.op}'.")
            if step.op in {"subtract", "add"}:
                l_unit = step_units.get(lref)
                r_unit = step_units.get(rref)
                if l_unit and r_unit and l_unit != r_unit:
                    errors.append(
                        f"UNIT_MISMATCH_ERROR: Step '{step.step_id}' cannot '{step.op}' {l_unit} ('{lref}') with {r_unit} ('{rref}')."
                    )

        defined_steps.add(step.step_id)
        step_ops[step.step_id] = step.op
        if step.op in {"get_row_amount", "sum_rows", "reverse_duplicate_impact"}:
            step_units[step.step_id] = "CURRENCY"
        elif step.op == "count_rows":
            step_units[step.step_id] = "COUNT"
        elif step.op == "ratio_pct":
            step_units[step.step_id] = "PCT"
        elif step.op == "get_summary_metric":
            step_units[step.step_id] = _summary_metric_unit(str(args.get("metric_key") or ""))
        elif step.op in {"add", "subtract"}:
            l_u = step_units.get(str(args.get("left_ref") or ""))
            r_u = step_units.get(str(args.get("right_ref") or ""))
            step_units[step.step_id] = l_u or r_u or "CURRENCY"
        elif step.op == "pal_compute":
            u = str(args.get("unit_kind") or "CURRENCY").upper()
            step_units[step.step_id] = u if u in {"CURRENCY", "COUNT", "PCT"} else "CURRENCY"
        elif step.op == "sql_query":
            u = str(args.get("unit_kind") or "CURRENCY").upper()
            step_units[step.step_id] = u if u in {"CURRENCY", "COUNT", "PCT"} else "CURRENCY"

    # Duplicate-Reversal & Sign / Adjusted-Denominator Sanity Checks
    dup_info = DuplicateDetectionEngine.detect(doc)
    step_by_id = {s.step_id: s for s in plan.steps}

    def _dup_direction_of_step(st: Optional[PlanStep]) -> Optional[str]:
        if st is None:
            return None
        if st.op == "get_summary_metric":
            mk = str((st.args or {}).get("metric_key") or "")
            if mk == "excess_duplicate_debits_total":
                return "DEBIT"
            if mk == "excess_duplicate_credits_total":
                return "CREDIT"
        if st.op == "sum_rows":
            src = step_by_id.get(str((st.args or {}).get("step_ref") or ""))
            if src is not None and src.op == "select_duplicate_excess_rows":
                d_arg = str((src.args or {}).get("direction") or "").upper()
                if d_arg in {"DEBIT", "CREDIT"}:
                    return d_arg
                # Infer direction from actual excess rows
                dirs = {g.get("direction") for g in (dup_info.get("duplicate_groups") or [])}
                if len(dirs) == 1:
                    return next(iter(dirs))
        return None

    for s in plan.steps:
        if s.op in {"add", "subtract"}:
            l_s = step_by_id.get(str((s.args or {}).get("left_ref") or ""))
            r_s = step_by_id.get(str((s.args or {}).get("right_ref") or ""))
            l_is_cb = (
                l_s is not None
                and l_s.op == "get_summary_metric"
                and "closing_balance" in str((l_s.args or {}).get("metric_key") or "")
            )
            r_dup_dir = _dup_direction_of_step(r_s)
            if l_is_cb and r_dup_dir == "DEBIT" and s.op == "subtract":
                errors.append(
                    "DUPLICATE_SIGN_ERROR: Reversing an excess DEBIT ADDS cash to closing balance (do not subtract); "
                    "use get_summary_metric('adjusted_closing_balance_after_duplicate_reversal') or op='reverse_duplicate_impact'."
                )
            elif l_is_cb and r_dup_dir == "CREDIT" and s.op == "add":
                errors.append(
                    "DUPLICATE_SIGN_ERROR: Reversing an excess CREDIT SUBTRACTS cash from closing balance (do not add); "
                    "use get_summary_metric('adjusted_closing_balance_after_duplicate_reversal') or op='reverse_duplicate_impact'."
                )
        elif s.op == "ratio_pct":
            num_s = step_by_id.get(str((s.args or {}).get("numerator_ref") or ""))
            den_s = step_by_id.get(str((s.args or {}).get("denominator_ref") or ""))
            if num_s is not None and num_s.op == "sum_rows" and den_s is not None and den_s.op == "get_summary_metric":
                src = step_by_id.get(str((num_s.args or {}).get("step_ref") or ""))
                den_key = str((den_s.args or {}).get("metric_key") or "")
                if (
                    src is not None
                    and src.op == "select_rows"
                    and bool((src.args or {}).get("exclude_exact_duplicates", False))
                ):
                    if den_key == "total_debits" and Decimal(str(dup_info.get("excess_duplicate_debits_total") or "0.00")) > 0:
                        errors.append(
                            "DEDUP_DENOMINATOR_ERROR: Denominator for post-deduplication debit ratio must be "
                            "get_summary_metric('adjusted_total_debits'), not gross 'total_debits'."
                        )
                    elif den_key == "total_credits" and Decimal(str(dup_info.get("excess_duplicate_credits_total") or "0.00")) > 0:
                        errors.append(
                            "DEDUP_DENOMINATOR_ERROR: Denominator for post-deduplication credit ratio must be "
                            "get_summary_metric('adjusted_total_credits'), not gross 'total_credits'."
                        )

    if _DUP_REVERSAL_RE.search(question or ""):
        if dup_info.get("excess_duplicate_row_uids"):
            uses_dup_op = any(
                s.op in {"select_duplicate_excess_rows", "reverse_duplicate_impact"}
                or (s.op == "select_rows" and bool((s.args or {}).get("exclude_exact_duplicates", False)))
                or (
                    s.op == "get_summary_metric"
                    and str((s.args or {}).get("metric_key") or "")
                    in {
                        "excess_duplicate_debits_total",
                        "excess_duplicate_credits_total",
                        "adjusted_total_debits",
                        "adjusted_total_credits",
                        "adjusted_closing_balance_after_duplicate_reversal",
                    }
                )
                for s in plan.steps
            )
            bad_closing_adj = False
            for s in plan.steps:
                if s.op in {"add", "subtract"}:
                    l_s = step_by_id.get(str((s.args or {}).get("left_ref") or ""))
                    r_s = step_by_id.get(str((s.args or {}).get("right_ref") or ""))
                    pair = (l_s, r_s)
                    touches_closing = any(
                        p is not None
                        and p.op == "get_summary_metric"
                        and "closing_balance" in str((p.args or {}).get("metric_key") or "")
                        for p in pair
                    )
                    if touches_closing:
                        other = r_s if (l_s and l_s.op == "get_summary_metric" and "closing_balance" in str((l_s.args or {}).get("metric_key") or "")) else l_s
                        if other is not None and other.op == "sum_rows":
                            src = step_by_id.get(str((other.args or {}).get("step_ref") or ""))
                            if src is not None and src.op == "select_rows":
                                if (src.args or {}).get("account_code_prefix") or (src.args or {}).get("keyword_contains"):
                                    bad_closing_adj = True
            if bad_closing_adj or not uses_dup_op:
                errors.append(
                    "DUPLICATE_REVERSAL_ERROR: Question asks to reverse/remove exact duplicate(s); "
                    "use op='reverse_duplicate_impact' / get_summary_metric('adjusted_closing_balance_after_duplicate_reversal') "
                    "and select_rows(..., exclude_exact_duplicates=True) instead of adding/subtracting a category sum."
                )

    return errors


def _row_numeric_amount(t) -> Optional[Decimal]:
    if t.is_blank_amount or (t.debit is None and t.credit is None and t.amount is None):
        return None
    if t.amount is not None:
        return t.amount
    cr = t.credit if t.credit is not None else Decimal("0.00")
    dr = t.debit if t.debit is not None else Decimal("0.00")
    return cr if cr > 0 else dr


def execute_query_plan(
    plan: ZeroTrustQueryPlan,
    doc: FinancialDocument,
    summary: Dict[str, Any],
    db_path: Optional[Path | str] = None,
    policy_ctx: Optional[AuditPolicyContext] = None,
) -> VerifiedExecutionBundle:
    """Execute a validated QueryPlan purely in Python Decimal (plus read-only minor-unit SQL & AST PAL)."""
    row_by_uid = {(t.row_uid or t.transaction_id): t for t in doc.transactions}
    dup_info = DuplicateDetectionEngine.detect(doc)
    dedup_metrics = _compute_dedup_summary_metrics(doc, summary, dup_info)
    excess_dup_uids: Set[str] = set(dup_info.get("excess_duplicate_row_uids") or [])
    scale_exp, scale_label = detect_document_scale(doc)
    step_values: Dict[str, Any] = {}
    step_uids: Dict[str, List[str]] = {}
    step_units: Dict[str, str] = {}
    step_kinds: Dict[str, SemanticKind] = {}
    metrics: List[VerifiedMetric] = []
    evidence_rows: List[Dict[str, Any]] = []
    seen_ev_uids: Set[str] = set()
    m_idx = 1

    def _add_ev(t) -> None:
        uid = t.row_uid or t.transaction_id
        if uid not in seen_ev_uids:
            seen_ev_uids.add(uid)
            amt = _row_numeric_amount(t)
            evidence_rows.append({
                "row_uid": uid,
                "sl_no": t.sl_no,
                "section": t.section,
                "date": t.date,
                "description": t.description,
                "account_code": t.account_code,
                "account_code_prefix": t.account_code_prefix,
                "reference": t.reference,
                "amount": format_money(amt, doc.currency) if amt is not None else None,
                "is_blank_amount": t.is_blank_amount,
            })

    for step in plan.steps:
        args = step.args or {}
        op = step.op

        if op == "select_rows":
            sec = str(args.get("section") or "").upper()
            sl_list = {str(x) for x in (args.get("sl_no_list") or [])}
            sl_range = args.get("sl_no_range")  # [start_int, end_int]
            req_uids = set(args.get("row_uids") or [])
            excl_uids = set(args.get("exclude_row_uids") or [])
            kw = str(args.get("keyword_contains") or "").strip().lower()
            acct_prefix = str(args.get("account_code_prefix") or "").strip()
            acct_prefixes = {str(p).strip() for p in (args.get("account_code_prefixes") or []) if str(p).strip()}
            has_acct_code = args.get("has_account_code")
            include_blanks = bool(args.get("include_blanks", False))
            include_subtotals = bool(args.get("include_subtotals", False))
            exclude_exact_duplicates = bool(args.get("exclude_exact_duplicates", False))
            only_blanks = bool(args.get("only_blanks", False))
            only_explicit_zeros = bool(args.get("only_explicit_zeros", False))
            min_amt = _parse_opt_decimal(args.get("min_amount"))
            max_amt = _parse_opt_decimal(args.get("max_amount"))
            strict_gt = _parse_opt_decimal(args.get("strict_gt"))
            strict_lt = _parse_opt_decimal(args.get("strict_lt"))

            matched = []
            for t in doc.transactions:
                if t.is_subtotal_row and not include_subtotals:
                    continue
                uid = t.row_uid or t.transaction_id
                if uid in excl_uids:
                    continue
                if exclude_exact_duplicates and uid in excess_dup_uids:
                    continue
                if req_uids and uid not in req_uids:
                    continue
                amt = _row_numeric_amount(t)
                is_blank = bool(t.is_blank_amount or amt is None)
                if sec and t.section.upper() != sec:
                    # Include explicit 0.00 rows (section='OTHER') when filtering by account_code_prefix unless strict_gt is set
                    if not (
                        acct_prefix
                        and sec in {"DEBIT", "CREDIT"}
                        and strict_gt is None
                        and not is_blank
                        and amt == Decimal("0")
                        and t.section.upper() == "OTHER"
                    ):
                        continue
                if sl_list and (t.sl_no or "") not in sl_list:
                    continue
                if isinstance(sl_range, list) and len(sl_range) == 2:
                    try:
                        s_num = int(str(t.sl_no or "0"))
                        if not (int(sl_range[0]) <= s_num <= int(sl_range[1])):
                            continue
                    except ValueError:
                        continue
                if acct_prefix and (t.account_code_prefix or "") != acct_prefix:
                    continue
                if acct_prefixes and (t.account_code_prefix or "") not in acct_prefixes:
                    continue
                if has_acct_code is True and not t.account_code:
                    continue
                if has_acct_code is False and t.account_code is not None:
                    continue
                if kw and kw not in (t.description or "").lower():
                    continue
                if only_blanks:
                    if not is_blank:
                        continue
                elif only_explicit_zeros:
                    if is_blank or amt != Decimal("0"):
                        continue
                else:
                    if not include_blanks and is_blank:
                        continue
                    if min_amt is not None and (amt is None or amt < min_amt):
                        continue
                    if max_amt is not None and (amt is None or amt > max_amt):
                        continue
                    if strict_gt is not None and (amt is None or amt <= strict_gt):
                        continue
                    if strict_lt is not None and (amt is None or amt >= strict_lt):
                        continue
                matched.append(t)
                _add_ev(t)

            step_values[step.step_id] = matched
            step_uids[step.step_id] = [t.row_uid or t.transaction_id for t in matched]

        elif op == "reverse_duplicate_impact":
            adj_cb_str = dedup_metrics.get("adjusted_closing_balance_after_duplicate_reversal")
            uids = list(dup_info.get("excess_duplicate_row_uids") or [])
            for uid in uids:
                if uid in row_by_uid:
                    _add_ev(row_by_uid[uid])
            token = f"M{m_idx}"
            m_idx += 1
            if adj_cb_str is None:
                step_values[step.step_id] = None
                step_uids[step.step_id] = uids
                metrics.append(VerifiedMetric(
                    token=token,
                    step_id=step.step_id,
                    value="N/A",
                    formatted="N/A",
                    formula="adjusted_closing_balance_after_duplicate_reversal = N/A",
                    source_row_uids=uids,
                ))
            else:
                adj_cb_val = Decimal(adj_cb_str)
                step_values[step.step_id] = adj_cb_val
                step_uids[step.step_id] = uids
                base_cb = summary.get("calculated_closing_balance")
                ex_dr = dedup_metrics["excess_duplicate_debits_total"]
                ex_cr = dedup_metrics["excess_duplicate_credits_total"]
                metrics.append(VerifiedMetric(
                    token=token,
                    step_id=step.step_id,
                    value=str(adj_cb_val.quantize(Q2, rounding=ROUND_HALF_UP)),
                    formatted=adj_cb_str,
                    formula=f"{base_cb} + {ex_dr} - {ex_cr} = {adj_cb_str}",
                    source_row_uids=uids,
                ))

        elif op == "select_duplicate_excess_rows":
            req_dir = str(args.get("direction") or "").strip().upper()
            matched = []
            for t in doc.transactions:
                uid = t.row_uid or t.transaction_id
                if uid not in excess_dup_uids:
                    continue
                if req_dir:
                    t_dir, _ = DuplicateDetectionEngine._dir_amt(t)
                    if t_dir != req_dir:
                        continue
                matched.append(t)
                _add_ev(t)
            step_values[step.step_id] = matched
            step_uids[step.step_id] = [t.row_uid or t.transaction_id for t in matched]

        elif op == "reverse_duplicate_impact":
            adj_cb_str = dedup_metrics.get("adjusted_closing_balance_after_duplicate_reversal")
            uids = list(dup_info.get("excess_duplicate_row_uids") or [])
            for uid in uids:
                if uid in row_by_uid:
                    _add_ev(row_by_uid[uid])
            token = f"M{m_idx}"
            m_idx += 1
            if adj_cb_str is None:
                step_values[step.step_id] = None
                step_uids[step.step_id] = uids
                metrics.append(VerifiedMetric(
                    token=token,
                    step_id=step.step_id,
                    value="N/A",
                    formatted="N/A",
                    formula="adjusted_closing_balance_after_duplicate_reversal = N/A",
                    source_row_uids=uids,
                ))
            else:
                adj_cb_val = Decimal(adj_cb_str)
                step_values[step.step_id] = adj_cb_val
                step_uids[step.step_id] = uids
                base_cb = summary.get("calculated_closing_balance")
                ex_dr = dedup_metrics["excess_duplicate_debits_total"]
                ex_cr = dedup_metrics["excess_duplicate_credits_total"]
                metrics.append(VerifiedMetric(
                    token=token,
                    step_id=step.step_id,
                    value=str(adj_cb_val.quantize(Q2, rounding=ROUND_HALF_UP)),
                    formatted=adj_cb_str,
                    formula=f"{base_cb} + {ex_dr} - {ex_cr} = {adj_cb_str}",
                    source_row_uids=uids,
                ))

        elif op == "sum_rows":
            rows = step_values.get(args["step_ref"], [])
            total = Decimal("0.00")
            uids: List[str] = []
            for t in rows:
                amt = _row_numeric_amount(t)
                if amt is not None:
                    total += amt
                    uids.append(t.row_uid or t.transaction_id)
            step_values[step.step_id] = total
            step_uids[step.step_id] = uids
            step_units[step.step_id] = "CURRENCY"
            step_kinds[step.step_id] = "SUBSET_TOTAL"
            token = f"M{m_idx}"
            m_idx += 1
            metrics.append(VerifiedMetric(
                token=token,
                step_id=step.step_id,
                value=str(total.quantize(Q2, rounding=ROUND_HALF_UP)),
                formatted=format_money(total, doc.currency) or "0.00",
                formula=f"SUM({', '.join(uids) or '0 rows'}) = {format_money(total, doc.currency)}",
                source_row_uids=uids,
                semantic_kind="SUBSET_TOTAL",
                unit_kind="CURRENCY",
                scale_exp=scale_exp,
            ))

        elif op == "count_rows":
            rows = step_values.get(args["step_ref"], [])
            cnt = Decimal(len(rows))
            uids = [t.row_uid or t.transaction_id for t in rows]
            step_values[step.step_id] = cnt
            step_uids[step.step_id] = uids
            step_units[step.step_id] = "COUNT"
            step_kinds[step.step_id] = "ROW_COUNT"
            token = f"M{m_idx}"
            m_idx += 1
            metrics.append(VerifiedMetric(
                token=token,
                step_id=step.step_id,
                value=str(int(cnt)),
                formatted=str(int(cnt)),
                formula=f"COUNT({args['step_ref']}) = {int(cnt)}",
                source_row_uids=uids,
                semantic_kind="ROW_COUNT",
                unit_kind="COUNT",
                scale_exp=0,
            ))

        elif op == "get_row_amount":
            t = row_by_uid[args["row_uid"]]
            _add_ev(t)
            amt = _row_numeric_amount(t) or Decimal("0.00")
            uid = t.row_uid or t.transaction_id
            step_values[step.step_id] = amt
            step_uids[step.step_id] = [uid]
            step_units[step.step_id] = "CURRENCY"
            step_kinds[step.step_id] = "ROW_AMOUNT"
            token = f"M{m_idx}"
            m_idx += 1
            metrics.append(VerifiedMetric(
                token=token,
                step_id=step.step_id,
                value=str(amt.quantize(Q2, rounding=ROUND_HALF_UP)),
                formatted=format_money(amt, doc.currency) or "0.00",
                formula=f"ROW({uid}: {t.description}) = {format_money(amt, doc.currency)}",
                source_row_uids=[uid],
                semantic_kind="ROW_AMOUNT",
                unit_kind="CURRENCY",
                scale_exp=scale_exp,
            ))

        elif op == "get_summary_metric":
            key = args["metric_key"]
            raw_v = summary.get(key)
            if raw_v is None and key == "reported_total_credits" and doc.reported_total_credits is not None:
                raw_v = format_money(doc.reported_total_credits, doc.currency)
            elif raw_v is None and key == "reported_total_debits" and doc.reported_total_debits is not None:
                raw_v = format_money(doc.reported_total_debits, doc.currency)
            elif raw_v is None and key in dedup_metrics:
                raw_v = dedup_metrics.get(key)
            sk = _summary_semantic_kind(key)
            uk = _summary_metric_unit(key)
            if raw_v is None:
                step_values[step.step_id] = None
                step_uids[step.step_id] = []
                step_units[step.step_id] = uk
                step_kinds[step.step_id] = sk
                token = f"M{m_idx}"
                m_idx += 1
                metrics.append(VerifiedMetric(
                    token=token,
                    step_id=step.step_id,
                    value="N/A",
                    formatted="N/A",
                    formula=f"SUMMARY.{key} = N/A",
                    source_row_uids=[],
                    semantic_kind=sk,
                    unit_kind=uk,
                    scale_exp=scale_exp if uk == "CURRENCY" else 0,
                ))
            else:
                val = Decimal(str(raw_v))
                step_values[step.step_id] = val
                step_uids[step.step_id] = []
                step_units[step.step_id] = uk
                step_kinds[step.step_id] = sk
                token = f"M{m_idx}"
                m_idx += 1
                metrics.append(VerifiedMetric(
                    token=token,
                    step_id=step.step_id,
                    value=str(val.quantize(Q2, rounding=ROUND_HALF_UP)) if "." in str(val) else str(val),
                    formatted=str(raw_v),
                    formula=f"SUMMARY.{key} = {raw_v}",
                    source_row_uids=[],
                    semantic_kind=sk,
                    unit_kind=uk,
                    scale_exp=scale_exp if uk == "CURRENCY" else 0,
                ))

        elif op in {"subtract", "add"}:
            def _to_dec(v: Any) -> Decimal:
                if isinstance(v, Decimal):
                    return v
                if isinstance(v, list):
                    return sum((_row_numeric_amount(t) or Decimal("0.00") for t in v), Decimal("0.00"))
                if v is None:
                    return Decimal("0.00")
                return Decimal(str(v))

            l_val: Decimal = _to_dec(step_values.get(args["left_ref"]))
            r_val: Decimal = _to_dec(step_values.get(args["right_ref"]))
            res_unit = step_units.get(args["left_ref"]) or step_units.get(args["right_ref"]) or "CURRENCY"
            l_kind = step_kinds.get(args["left_ref"])
            r_kind = step_kinds.get(args["right_ref"])
            if res_unit == "COUNT":
                res_sk: SemanticKind = "COUNT_DELTA"
            elif op == "subtract" and (l_kind == "FOOTING_VARIANCE" or r_kind == "FOOTING_VARIANCE" or "reported_" in str(args.get("left_ref")) or "reported_" in str(args.get("right_ref"))):
                res_sk = "FOOTING_VARIANCE"
            else:
                # Check if either side came from a reported_* summary step
                l_step_obj = next((s for s in plan.steps if s.step_id == args["left_ref"]), None)
                r_step_obj = next((s for s in plan.steps if s.step_id == args["right_ref"]), None)
                touches_reported = any(
                    s is not None and s.op == "get_summary_metric" and str((s.args or {}).get("metric_key") or "").startswith("reported_")
                    for s in (l_step_obj, r_step_obj)
                )
                res_sk = "FOOTING_VARIANCE" if (op == "subtract" and touches_reported) else "DELTA_METRIC"

            res = (l_val - r_val) if op == "subtract" else (l_val + r_val)
            uids = list(dict.fromkeys(step_uids.get(args["left_ref"], []) + step_uids.get(args["right_ref"], [])))
            step_values[step.step_id] = res
            step_uids[step.step_id] = uids
            step_units[step.step_id] = res_unit
            step_kinds[step.step_id] = res_sk
            sym = "-" if op == "subtract" else "+"
            token = f"M{m_idx}"
            m_idx += 1
            if res_unit == "COUNT":
                fmt_l = str(int(l_val)) if l_val == int(l_val) else str(l_val)
                fmt_r = str(int(r_val)) if r_val == int(r_val) else str(r_val)
                fmt_res = str(int(res)) if res == int(res) else str(res)
                val_str = fmt_res
            else:
                fmt_l = format_money(l_val, doc.currency) or "0.00"
                fmt_r = format_money(r_val, doc.currency) or "0.00"
                fmt_res = format_money(res, doc.currency) or "0.00"
                val_str = str(res.quantize(Q2, rounding=ROUND_HALF_UP))
            metrics.append(VerifiedMetric(
                token=token,
                step_id=step.step_id,
                value=val_str,
                formatted=fmt_res,
                formula=f"{fmt_l} {sym} {fmt_r} = {fmt_res}",
                source_row_uids=uids,
                semantic_kind=res_sk,
                unit_kind=res_unit,
                scale_exp=scale_exp if res_unit == "CURRENCY" else 0,
            ))

        elif op == "ratio_pct":
            def _to_dec_r(v: Any) -> Decimal:
                if isinstance(v, Decimal):
                    return v
                if isinstance(v, list):
                    return sum((_row_numeric_amount(t) or Decimal("0.00") for t in v), Decimal("0.00"))
                if v is None:
                    return Decimal("0.00")
                return Decimal(str(v))

            num: Decimal = _to_dec_r(step_values.get(args["numerator_ref"]))
            den: Decimal = _to_dec_r(step_values.get(args["denominator_ref"]))
            pct = ((num / den) * HUNDRED).quantize(Q2, rounding=ROUND_HALF_UP) if den != Decimal("0") else Decimal("0.00")
            uids = list(dict.fromkeys(step_uids.get(args["numerator_ref"], []) + step_uids.get(args["denominator_ref"], [])))
            step_values[step.step_id] = pct
            step_uids[step.step_id] = uids
            step_units[step.step_id] = "PCT"
            step_kinds[step.step_id] = "RATIO_PCT"
            token = f"M{m_idx}"
            m_idx += 1
            metrics.append(VerifiedMetric(
                token=token,
                step_id=step.step_id,
                value=str(pct),
                formatted=f"{pct}%",
                formula=f"({format_money(num, doc.currency)} / {format_money(den, doc.currency)}) * 100 = {pct}%",
                source_row_uids=uids,
                semantic_kind="RATIO_PCT",
                unit_kind="PCT",
                scale_exp=0,
            ))

        elif op == "group_sum":
            rows = step_values.get(args["step_ref"], [])
            by = str(args.get("by_field") or "section")
            groups: Dict[str, Decimal] = {}
            for t in rows:
                k = str(getattr(t, by, None) or "OTHER")
                amt = _row_numeric_amount(t) or Decimal("0.00")
                groups[k] = groups.get(k, Decimal("0.00")) + amt
            step_values[step.step_id] = {k: format_money(v, doc.currency) for k, v in groups.items()}
            step_uids[step.step_id] = [t.row_uid or t.transaction_id for t in rows]

        elif op == "find_exact_matches":
            l_sec = str(args.get("left_section") or "INCOME").upper()
            r_sec = str(args.get("right_section") or "EXPENDITURE").upper()
            left_map = {
                _row_numeric_amount(t): t
                for t in doc.transactions
                if not t.is_subtotal_row and t.section.upper() == l_sec and (_row_numeric_amount(t) or Decimal("0")) > 0
            }
            matches = []
            for t in doc.transactions:
                if t.is_subtotal_row or t.section.upper() != r_sec:
                    continue
                amt = _row_numeric_amount(t)
                if amt in left_map:
                    matches.append(t)
                    _add_ev(left_map[amt])
                    _add_ev(t)
            step_values[step.step_id] = matches
            step_uids[step.step_id] = [t.row_uid or t.transaction_id for t in matches]

        elif op == "sql_query":
            sql_text = str(args.get("sql") or "")
            u_kind = str(args.get("unit_kind") or "CURRENCY").upper()
            sql_params = args.get("params")
            rows_out = execute_readonly_sql(db_path, sql_text, params=sql_params) if db_path else []
            val_dec: Optional[Decimal] = None
            if rows_out:
                first_row = rows_out[0]
                for k, v in first_row.items():
                    if v is None:
                        continue
                    if str(k).endswith("_minor") and isinstance(v, (int, float)):
                        val_dec = minor_to_decimal(int(v), doc.currency)
                        break
                    if isinstance(v, (int, float)):
                        val_dec = Decimal(str(v))
                        break
            if val_dec is None:
                val_dec = Decimal("0") if u_kind == "COUNT" else Decimal("0.00")
            step_values[step.step_id] = val_dec
            step_uids[step.step_id] = []
            step_units[step.step_id] = u_kind if u_kind in {"CURRENCY", "COUNT", "PCT"} else "CURRENCY"
            sk_sql: SemanticKind = "ROW_COUNT" if u_kind == "COUNT" else "SUBSET_TOTAL"
            step_kinds[step.step_id] = sk_sql
            token = f"M{m_idx}"
            m_idx += 1
            fmt_sql = str(int(val_dec)) if u_kind == "COUNT" else (format_money(val_dec, doc.currency) or str(val_dec))
            metrics.append(VerifiedMetric(
                token=token,
                step_id=step.step_id,
                value=fmt_sql if u_kind == "COUNT" else str(val_dec.quantize(Q2, rounding=ROUND_HALF_UP)),
                formatted=fmt_sql,
                formula=f"SQL_RO({sql_text[:70]}...) = {fmt_sql}",
                source_row_uids=[],
                semantic_kind=sk_sql,
                unit_kind=step_units[step.step_id],
                scale_exp=scale_exp if step_units[step.step_id] == "CURRENCY" else 0,
            ))

        elif op == "pal_compute":
            code_text = str(args.get("code") or "")
            u_kind = str(args.get("unit_kind") or "CURRENCY").upper()
            ref_id = args.get("step_ref")
            raw_src = step_values.get(ref_id) if ref_id else None
            src_rows = raw_src if isinstance(raw_src, list) else doc.transactions
            row_dicts = [
                {
                    "row_uid": t.row_uid or t.transaction_id,
                    "sl_no": t.sl_no,
                    "section": t.section,
                    "date": t.date,
                    "description": t.description,
                    "debit": t.debit or Decimal("0.00"),
                    "credit": t.credit or Decimal("0.00"),
                    "amount": _row_numeric_amount(t),
                    "is_blank_amount": t.is_blank_amount,
                    "is_subtotal_row": t.is_subtotal_row,
                }
                if hasattr(t, "transaction_id")
                else dict(t)
                for t in (src_rows or [])
            ]
            pal_steps = {
                k: v for k, v in step_values.items() if isinstance(v, (Decimal, int))
            }
            pal_out = execute_pal_code(code_text, rows=row_dicts, policy_ctx=policy_ctx, extra_vars={"STEPS": pal_steps})
            raw_res = pal_out.get("result")
            if isinstance(raw_res, FinancialQuantity):
                val_dec = raw_res.value
                u_kind = "COUNT" if raw_res.kind == "COUNT" else ("PCT" if raw_res.kind == "PERCENT" else "CURRENCY")
            elif isinstance(raw_res, Decimal):
                val_dec = raw_res
            elif isinstance(raw_res, int) and not isinstance(raw_res, bool):
                val_dec = Decimal(raw_res)
            else:
                val_dec = Decimal("0.00")
            uids = [r.get("row_uid", "") for r in row_dicts if r.get("row_uid")]
            step_values[step.step_id] = val_dec
            step_uids[step.step_id] = uids
            step_units[step.step_id] = u_kind if u_kind in {"CURRENCY", "COUNT", "PCT"} else "CURRENCY"
            step_kinds[step.step_id] = "POLICY_COMPUTED"
            token = f"M{m_idx}"
            m_idx += 1
            fmt_pal = (
                str(int(val_dec))
                if step_units[step.step_id] == "COUNT" and val_dec == int(val_dec)
                else (f"{val_dec.quantize(Q2, rounding=ROUND_HALF_UP)}%" if step_units[step.step_id] == "PCT" else (format_money(val_dec, doc.currency) or str(val_dec)))
            )
            metrics.append(VerifiedMetric(
                token=token,
                step_id=step.step_id,
                value=str(int(val_dec)) if step_units[step.step_id] == "COUNT" and val_dec == int(val_dec) else str(val_dec.quantize(Q2, rounding=ROUND_HALF_UP)),
                formatted=fmt_pal,
                formula=f"PAL({args.get('label') or step.step_id}) = {fmt_pal}",
                source_row_uids=uids,
                semantic_kind="POLICY_COMPUTED",
                unit_kind=step_units[step.step_id],
                scale_exp=scale_exp if step_units[step.step_id] == "CURRENCY" else 0,
            ))

    return VerifiedExecutionBundle(
        document_id=doc.document_id,
        document_profile=doc.document_profile.value,
        feasibility=plan.feasibility,
        missing_evidence=plan.missing_evidence,
        false_premise_notes=plan.false_premise_notes,
        metrics=metrics,
        evidence_rows=evidence_rows,
        source_row_uids=list(seen_ev_uids),
        policy_parameters=[p.model_dump() for p in (policy_ctx.parameters if policy_ctx else [])],
        document_scale_label=scale_label,
    )


# ---------------------------------------------------------------------------
# Stage 3 & 4: Placeholder Resolver + Post-Generation Verification Gate
# ---------------------------------------------------------------------------

_PLACEHOLDER_RE = re.compile(r"\{\{([A-Za-z0-9_\.]+)\}\}")
_PCT_MUL_EQUATION_RE = re.compile(
    r"\(?\s*(?:₹|\$|€|£)?\s*(\d[\d,]*(?:\.\d+)?)\s*/\s*(?:₹|\$|€|£)?\s*(\d[\d,]*(?:\.\d+)?)\s*\)?\s*(?:\*|×|\\times)\s*100\s*=\s*(\d[\d,]*(?:\.\d+)?)\s*%?"
)
_EQUATION_RE = re.compile(
    r"(?:₹|\$|€|£)?\s*(\d[\d,]*(?:\.\d+)?)\s*([+\-/])\s*(?:₹|\$|€|£)?\s*(\d[\d,]*(?:\.\d+)?)\s*=\s*(?:₹|\$|€|£)?\s*(\d[\d,]*(?:\.\d+)?)(%?)"
)
_NUMBER_IN_PROSE_RE = re.compile(r"(?:₹|\$|€|£)?\s*\d[\d,]*(?:\.\d+)?%?")


def resolve_placeholders(
    prose: str,
    bundle: VerifiedExecutionBundle,
    doc: FinancialDocument,
    summary: Dict[str, Any],
) -> Tuple[str, List[str]]:
    """Resolve {{M1}}, {{ROW_<uid>}}, and {{SUMMARY.<key>}} tokens deterministically."""
    token_map: Dict[str, str] = {m.token: m.formatted for m in bundle.metrics}
    for t in doc.transactions:
        uid = t.row_uid or t.transaction_id
        amt = _row_numeric_amount(t)
        token_map[f"ROW_{uid}"] = format_money(amt, doc.currency) if amt is not None else "NULL (blank)"
    for k in ALLOWED_SUMMARY_KEYS:
        v = summary.get(k)
        token_map[f"SUMMARY.{k}"] = str(v) if v is not None else "N/A"
    for k, v in summary.items():
        if v is not None:
            token_map[f"SUMMARY.{k}"] = str(v)
    if token_map.get("SUMMARY.reported_total_credits") in (None, "N/A") and doc.reported_total_credits is not None:
        token_map["SUMMARY.reported_total_credits"] = format_money(doc.reported_total_credits, doc.currency) or "N/A"
    if token_map.get("SUMMARY.reported_total_debits") in (None, "N/A") and doc.reported_total_debits is not None:
        token_map["SUMMARY.reported_total_debits"] = format_money(doc.reported_total_debits, doc.currency) or "N/A"
    dup_info = DuplicateDetectionEngine.detect(doc)
    dedup_metrics = _compute_dedup_summary_metrics(doc, summary, dup_info)
    for dk, dv in dedup_metrics.items():
        token_map[f"SUMMARY.{dk}"] = dv if dv is not None else "N/A"

    unresolved: List[str] = []

    def _repl(m: re.Match) -> str:
        key = m.group(1)
        if key in token_map:
            return token_map[key]
        unresolved.append(f"Unresolved placeholder '{{{{{key}}}}}'")
        return m.group(0)

    resolved = _PLACEHOLDER_RE.sub(_repl, prose)
    return resolved, unresolved


def _norm_num_str(s: str) -> Optional[Decimal]:
    raw = (s or "").replace("%", "").strip()
    if not raw:
        return None
    cleaned, _ = normalize_numeric_string(raw)
    if not cleaned:
        return None
    try:
        return Decimal(cleaned)
    except InvalidOperation:
        return None


def verify_generated_prose(
    prose: str,
    bundle: VerifiedExecutionBundle,
    doc: FinancialDocument,
    summary: Dict[str, Any],
    audit_run: Optional[Dict[str, Any]] = None,
    findings: Optional[List[Dict[str, Any]]] = None,
    finish_reason: Optional[str] = None,
    question: str = "",
) -> List[str]:
    """
    Stage 4 Post-Generation Verification Gate:
      1. No unresolved {{...}} placeholders
      2. Truncation check (finish_reason == 'length', unclosed table/sentence)
      3. Programmatic Equation Verifier (Decimal, tolerance 0.01)
      4. Strict Numeric Grounding Check
      5. Verdict Consistency Check
    """
    errors: List[str] = []

    if finish_reason == "length":
        errors.append("TRUNCATED_RESPONSE: LLM output reached max_tokens (finish_reason='length').")

    stripped_prose = (prose or "").rstrip()
    if stripped_prose:
        last_line = stripped_prose.splitlines()[-1].strip()
        if ("|---" in stripped_prose or "| ---" in stripped_prose) and last_line.startswith("|") and not last_line.endswith("|"):
            errors.append("TRUNCATED_RESPONSE: Unclosed Markdown table row at end of output.")
        elif re.search(r"(?:e\.g\.|i\.e\.|[,:\(\[])$", stripped_prose):
            errors.append("TRUNCATED_RESPONSE: Output ends mid-sentence.")

    # 1. Unresolved placeholders
    leftover = _PLACEHOLDER_RE.findall(prose)
    if leftover:
        errors.append(f"Unresolved placeholder(s) remaining: {leftover}")

    # 2a. Percentage multiplication equations: (A / B) * 100 = C%
    for m in _PCT_MUL_EQUATION_RE.finditer(prose):
        a = _norm_num_str(m.group(1))
        b = _norm_num_str(m.group(2))
        c = _norm_num_str(m.group(3))
        if a is None or b is None or c is None:
            continue
        if b == Decimal("0"):
            errors.append(f"Division by zero in prose equation: {m.group(0)}")
            continue
        expected = (a / b) * HUNDRED
        dec_places = len(m.group(3).split(".")[1]) if "." in m.group(3) else 0
        tol = Decimal("10") ** (-dec_places) if dec_places >= 3 else Decimal("0.01")
        if abs(expected - c) > tol:
            errors.append(
                f"False arithmetic equation in prose: '{m.group(0).strip()}' (expected {expected.quantize(tol, rounding=ROUND_HALF_UP)}, got {c})."
            )

    # 2b. Binary equations: A + B = C, A - B = C, A / B = C%
    for m in _EQUATION_RE.finditer(prose):
        a = _norm_num_str(m.group(1))
        op = m.group(2)
        b = _norm_num_str(m.group(3))
        c = _norm_num_str(m.group(4))
        is_pct = bool(m.group(5))
        if a is None or b is None or c is None:
            continue
        if op == "+":
            expected = a + b
        elif op == "-":
            expected = a - b
        elif op == "/":
            if b == Decimal("0"):
                errors.append(f"Division by zero in prose equation: {m.group(0)}")
                continue
            expected = (a / b) * HUNDRED if is_pct else (a / b)
        else:
            continue
        dec_places = len(m.group(4).split(".")[1]) if "." in m.group(4) else 0
        tol = Decimal("10") ** (-dec_places) if (is_pct and dec_places >= 3) else Decimal("0.05")
        if abs(expected - c) > tol:
            errors.append(
                f"False arithmetic equation in prose: '{m.group(0).strip()}' (expected {expected.quantize(Q2)}, got {c})."
            )

    # 3. Strict Numeric Grounding Check
    allowed_nums: Set[Decimal] = {Decimal("0"), Decimal("100")}
    for m in bundle.metrics:
        nv = _norm_num_str(m.value)
        if nv is not None:
            allowed_nums.add(abs(nv))
            allowed_nums.add(nv)
    for ev in bundle.evidence_rows:
        for field_k in ("amount", "sl_no"):
            nv = _norm_num_str(str(ev.get(field_k) or ""))
            if nv is not None:
                allowed_nums.add(abs(nv))
    for v in summary.values():
        nv = _norm_num_str(str(v or ""))
        if nv is not None:
            allowed_nums.add(abs(nv))
            allowed_nums.add(nv)
    for f in (findings or []):
        for key in ("expected_value", "actual_value", "variance"):
            raw = f.get(key)
            if isinstance(raw, dict):
                for sub_v in raw.values():
                    nv = _norm_num_str(str(sub_v or ""))
                    if nv is not None:
                        allowed_nums.add(abs(nv))
            elif raw is not None:
                nv = _norm_num_str(str(raw))
                if nv is not None:
                    allowed_nums.add(abs(nv))

    for m in _NUMBER_IN_PROSE_RE.finditer(question or ""):
        nv = _norm_num_str(m.group(0).strip())
        if nv is not None and nv == int(nv) and Decimal("1900") <= nv <= Decimal("2100"):
            allowed_nums.add(nv)
        elif nv is not None and len(m.group(0).strip()) <= 4 and "$" not in m.group(0) and "₹" not in m.group(0) and "%" not in m.group(0):
            allowed_nums.add(nv)

    for match in _NUMBER_IN_PROSE_RE.finditer(prose):
        tok = match.group(0).strip()
        nv = _norm_num_str(tok)
        if nv is None:
            continue
        # Allow small integer step/list numbers <= 20
        if nv == int(nv) and Decimal("1") <= nv <= Decimal("20") and "." not in tok and "%" not in tok:
            continue
        # Allow regulatory section/part/year numbers (e.g. 12 CFR Part 225.8, FY 2024, 30 days)
        ctx_before = prose[max(0, match.start() - 25) : match.start()].lower()
        if re.search(r"(?:cfr|part|section|sec\.|rule|§|fy|calendar)\s*$", ctx_before) or re.search(r"225\.\d+", tok):
            continue
        if abs(nv) not in allowed_nums and nv not in allowed_nums:
            # Also check 2-decimal quantized match
            if not any(abs(abs(nv) - a) <= Decimal("0.01") for a in allowed_nums):
                errors.append(f"Ungrounded numeric value in prose: '{tok}'.")

    # 4. Verdict Consistency Check
    low = prose.lower()
    overall = (audit_run or {}).get("overall_audit_status")
    if overall == "FAIL":
        if any(phrase in low for phrase in ("overall audit passed", "statement passed all", "reconciles with no issues")):
            errors.append("Verdict contradiction: prose claims audit passed while overall_audit_status is FAIL.")
    if doc.document_profile == DocumentProfile.INCOME_EXPENDITURE:
        if "closing bank balance is" in low or "reconciles to the closing bank balance" in low:
            errors.append("Verdict contradiction: INCOME_EXPENDITURE document has no closing bank balance.")

    # 5. Semantic Unit-Phrase Guard (prevents COUNT / COUNT_DELTA from being called a currency discrepancy)
    currency_vals: Set[Decimal] = set()
    count_metrics: List[VerifiedMetric] = []
    for m in bundle.metrics:
        nv = _norm_num_str(m.value)
        if nv is None:
            continue
        if m.semantic_kind in {"ROW_COUNT", "COUNT_DELTA"} or m.unit_kind == "COUNT":
            count_metrics.append(m)
        else:
            currency_vals.add(abs(nv))
            currency_vals.add(nv)

    for cm in count_metrics:
        nv = _norm_num_str(cm.value)
        if nv is None or nv in currency_vals or abs(nv) in currency_vals:
            continue
        val_tok = re.escape(cm.formatted)
        # Flag if count/count-delta appears immediately next to currency or footing variance labels
        bad_ctx = re.compile(
            rf"(?:discrepancy|variance|shortfall|misstatement|footing)\s+(?:of\s+)?{val_tok}\b|"
            rf"\b{val_tok}(?:\.00)?\s*(?:million\s+)?(?:eur|usd|inr|gbp|million|rupees|dollars|euros)\b",
            flags=re.IGNORECASE,
        )
        if bad_ctx.search(prose):
            errors.append(
                f"SEMANTIC_UNIT_MISMATCH: Metric {cm.token} ({cm.formatted}) has semantic_kind='{cm.semantic_kind}' "
                f"(unit='{cm.unit_kind}') and cannot be described as a currency amount or footing discrepancy."
            )

    return errors


_CLAIM_COMPATIBILITY: Dict[str, Set[str]] = {
    "ROW_COUNT": {"ROW_COUNT"},
    "COUNT_DELTA": {"COUNT_DELTA", "ROW_COUNT"},
    "RATIO_PCT": {"RATIO_PCT"},
    "FOOTING_VARIANCE": {"FOOTING_VARIANCE", "DELTA_METRIC"},
    "SUBSET_TOTAL": {"SUBSET_TOTAL", "BALANCE_TOTAL"},
    "ROW_AMOUNT": {"ROW_AMOUNT", "SUBSET_TOTAL", "BALANCE_TOTAL"},
    "BALANCE_TOTAL": {"BALANCE_TOTAL", "SUBSET_TOTAL"},
    "NET_MOVEMENT": {"NET_MOVEMENT", "BALANCE_TOTAL", "DELTA_METRIC"},
    "DELTA_METRIC": {"DELTA_METRIC", "FOOTING_VARIANCE", "NET_MOVEMENT"},
    "POLICY_COMPUTED": {"POLICY_COMPUTED", "BALANCE_TOTAL", "SUBSET_TOTAL", "RATIO_PCT", "ROW_COUNT", "DELTA_METRIC"},
}


def validate_audit_claims(
    claims_resp: AuditClaimsResponse,
    bundle: VerifiedExecutionBundle,
    doc: FinancialDocument,
    summary: Dict[str, Any],
    audit_run: Optional[Dict[str, Any]] = None,
    findings: Optional[List[Dict[str, Any]]] = None,
    question: str = "",
) -> List[str]:
    """Deterministic Semantic Compatibility Gate for structured AuditClaim outputs."""
    errors: List[str] = []
    by_token = {m.token: m for m in bundle.metrics}
    if not claims_resp.claims:
        errors.append("EMPTY_AUDIT_CLAIMS: Stage 3 emitted zero AuditClaim objects.")
        return errors

    for idx, cl in enumerate(claims_resp.claims, start=1):
        m = by_token.get(cl.metric_token)
        if m is None:
            errors.append(f"Claim #{idx}: unknown metric_token '{cl.metric_token}'.")
            continue
        allowed_cats = _CLAIM_COMPATIBILITY.get(m.semantic_kind, {m.semantic_kind})
        if cl.claim_category not in allowed_cats:
            errors.append(
                f"SEMANTIC_CLAIM_MISMATCH: Claim #{idx} binds {cl.metric_token} "
                f"(semantic_kind={m.semantic_kind}) to incompatible claim_category='{cl.claim_category}'."
            )
        stmt_errs = verify_generated_prose(
            cl.statement,
            bundle,
            doc,
            summary,
            audit_run=audit_run,
            findings=findings,
            question=question,
        )
        errors.extend(f"Claim #{idx}: {e}" for e in stmt_errs)

    if claims_resp.conclusion:
        conc_errs = verify_generated_prose(
            claims_resp.conclusion,
            bundle,
            doc,
            summary,
            audit_run=audit_run,
            findings=findings,
            question=question,
        )
        errors.extend(f"Conclusion: {e}" for e in conc_errs)

    return errors


def render_verified_claims_markdown(
    claims_resp: AuditClaimsResponse,
    bundle: VerifiedExecutionBundle,
) -> str:
    """Render semantically validated AuditClaim objects anchored to their true metric formulas."""
    by_token = {m.token: m for m in bundle.metrics}
    lines: List[str] = ["### Verified Audit Claims"]
    for cl in claims_resp.claims:
        m = by_token.get(cl.metric_token)
        if m is None:
            continue
        lines.append(
            f"- **[{cl.claim_category} · `{m.token}` = {m.formatted}]** {cl.statement.strip()} *(Formula: `{m.formula}`)*"
        )
    if claims_resp.conclusion.strip():
        lines.append(f"\n**Conclusion:** {claims_resp.conclusion.strip()}")
    return "\n".join(lines)


def render_markdown_from_bundle(
    bundle: VerifiedExecutionBundle,
    findings: List[Dict[str, Any]],
    audit_run: Optional[Dict[str, Any]] = None,
    currency: str = "",
) -> str:
    """Render a clean, deterministic Markdown report (tables, equations, status) purely in Python."""
    overall = (audit_run or {}).get("overall_audit_status") or "REVIEW"
    lines: List[str] = [f"## Audit & Reconciliation Report ({bundle.document_id})"]
    meta_parts = [f"**Profile:** `{bundle.document_profile}`", f"**Audit Status:** {overall}"]
    if currency:
        meta_parts.append(f"**Currency:** `{currency}`")
    lines.append(" · ".join(meta_parts))

    if bundle.feasibility == "NOT_IN_EVIDENCE":
        lines.append("")
        lines.append(f"**Status: NOT_IN_EVIDENCE** — Missing required evidence: {', '.join(bundle.missing_evidence)}.")
        return "\n".join(lines)

    if bundle.false_premise_notes:
        lines.append("")
        lines.append(f"**False-Premise Notice:** {' '.join(bundle.false_premise_notes)}")

    if bundle.policy_parameters:
        lines.append("")
        lines.append("### Bound Policy Parameters")
        lines.append("| Key | Value | Unit | Source Quote |")
        lines.append("| --- | ---: | --- | --- |")
        for p in bundle.policy_parameters:
            u_str = f"{p.get('currency')} ({p.get('scale_exp')})" if p.get("kind") == "CURRENCY" and p.get("currency") not in (None, "NONE") else str(p.get("kind") or "")
            note = f" *({p.get('scale_note')})*" if p.get("scale_note") else ""
            lines.append(f"| `{p.get('key')}` | **{p.get('value')}** | {u_str} | {p.get('source_quote')}{note} |")

    if bundle.metrics:
        lines.append("")
        lines.append("### Verified Computations")
        lines.append("| Token | Step | Kind | Formula | Verified Value |")
        lines.append("| --- | --- | --- | --- | ---: |")
        for m in bundle.metrics:
            formula_clean = m.formula.replace("|", "/")
            fmt_val = "N/A" if (m.formatted is None or str(m.formatted).strip() in {"", "None"}) else str(m.formatted)
            lines.append(f"| `{m.token}` | `{m.step_id}` | `{m.semantic_kind}` | {formula_clean} | **{fmt_val}** |")

    if bundle.evidence_rows:
        lines.append("")
        lines.append(f"### Matched Line Items ({len(bundle.evidence_rows)} rows)")
        lines.append("| # | Section | Description | Amount |")
        lines.append("| --- | --- | --- | ---: |")
        for r in bundle.evidence_rows[:40]:
            sl = str(r.get("sl_no") or r.get("row_uid") or "").replace("|", "/")
            sec = str(r.get("section") or "").replace("|", "/")
            desc = str(r.get("description") or "").replace("|", "/")
            amt = "BLANK" if r.get("is_blank_amount") else str(r.get("amount") if r.get("amount") is not None else "0.00")
            lines.append(f"| {sl} | {sec} | {desc} | {amt} |")
        if len(bundle.evidence_rows) > 40:
            lines.append(f"\n*Showing first 40 of {len(bundle.evidence_rows)} matched rows.*")

    active_findings = [f for f in findings if f.get("status") in {"FAIL", "REVIEW", "PASS"}]
    if active_findings:
        lines.append("")
        lines.append("### Deterministic Audit Findings")
        for f in active_findings:
            var_note = f" (variance: `{json.dumps(f.get('variance'))}`)" if f.get("variance") else ""
            lines.append(f"- **{f.get('rule_id')}** — **{f.get('status')}**: {f.get('summary')}{var_note}")

    return "\n".join(lines)


def build_deterministic_fallback_report(
    bundle: VerifiedExecutionBundle,
    findings: List[Dict[str, Any]],
) -> str:
    """Fail-closed pure-Python report rendered directly from VerifiedExecutionBundle."""
    return render_markdown_from_bundle(bundle, findings)


class ZeroTrustQAPipeline:
    """
    End-to-end 4-stage zero-hallucination Q&A orchestrator with fail-closed fallback
    and full `qa_audit_logs` persistence.
    """

    _PLANNER_SCHEMA: Dict[str, Any] = {
        "type": "json_schema",
        "json_schema": {
            "name": "ZeroTrustQueryPlan",
            "strict": False,
            "schema": ZeroTrustQueryPlan.model_json_schema(),
        },
    }

    def __init__(
        self,
        db: DatabaseManager,
        llm_callable: Optional[Callable[[str, str, Optional[Dict[str, Any]]], Any]] = None,
        model_name: str = "Ministral-3-14B-Reasoning-2512-Q4_K_M",
    ) -> None:
        self.db = db
        self.doc_repo = DocumentRepository(db)
        self.fin_repo = FinancialRepository(db)
        self.audit_repo = AuditRepository(db)
        self.llm_callable = llm_callable
        self.model_name = model_name

    @staticmethod
    def _unpack_llm_response(resp: Any) -> Tuple[str, Optional[str]]:
        if isinstance(resp, dict):
            return str(resp.get("content") or ""), resp.get("finish_reason")
        if hasattr(resp, "content"):
            return str(getattr(resp, "content") or ""), getattr(resp, "finish_reason", None)
        return str(resp or ""), None

    @staticmethod
    def _build_line_catalog(doc: FinancialDocument) -> List[Dict[str, Any]]:
        return [
            {
                "row_uid": t.row_uid or t.transaction_id,
                "sl_no": t.sl_no,
                "section": t.section,
                "date": t.date,
                "description": t.description,
                "account_code": t.account_code,
                "account_code_prefix": t.account_code_prefix,
                "reference": t.reference,
                "amount": format_money(_row_numeric_amount(t), doc.currency),
                "is_blank_amount": t.is_blank_amount,
                "is_subtotal_row": t.is_subtotal_row,
            }
            for t in doc.transactions
        ]

    @staticmethod
    def _fallback_plan(
        question: str,
        doc: FinancialDocument,
        findings: List[Dict[str, Any]],
    ) -> ZeroTrustQueryPlan:
        ql = (question or "").lower()
        if doc.document_profile == DocumentProfile.INCOME_EXPENDITURE and any(
            k in ql for k in ("closing bank balance", "bank balance", "reconciled directly to a closing bank")
        ):
            return ZeroTrustQueryPlan(
                feasibility="NOT_IN_EVIDENCE",
                missing_evidence=["opening_bank_balance", "closing_bank_balance", "cash_or_bank_ledger"],
                steps=[],
            )
        bal2 = next((f for f in findings if f.get("rule_id") == "BAL-002"), None)
        if bal2 and "why did bal-002 fail" in ql and bal2.get("status") == "PASS":
            return ZeroTrustQueryPlan(
                feasibility="FALSE_PREMISE",
                false_premise_notes=["BAL-002 status is PASS, not FAIL."],
                steps=[],
            )
        steps = [
            PlanStep(step_id="s1", op="get_summary_metric", args={"metric_key": "total_credits"}),
            PlanStep(step_id="s2", op="get_summary_metric", args={"metric_key": "total_debits"}),
            PlanStep(step_id="s3", op="get_summary_metric", args={"metric_key": "calculated_net_movement"}),
        ]
        if doc.document_profile == DocumentProfile.BANK_STATEMENT and "reconcil" in ql:
            steps.extend([
                PlanStep(step_id="s4", op="get_summary_metric", args={"metric_key": "calculated_closing_balance"}),
                PlanStep(step_id="s5", op="get_summary_metric", args={"metric_key": "closing_balance_variance"}),
            ])
        return ZeroTrustQueryPlan(feasibility="ANSWERABLE", steps=steps)

    def _plan_with_llm(
        self,
        question: str,
        doc: FinancialDocument,
        summary: Dict[str, Any],
        findings: List[Dict[str, Any]],
        repair_error: Optional[str] = None,
        policy_ctx: Optional[AuditPolicyContext] = None,
    ) -> Optional[ZeroTrustQueryPlan]:
        if self.llm_callable is None:
            return None
        sys_p = (
            "You are a zero-trust BFSI Query Planner. Output ONLY valid JSON matching ZeroTrustQueryPlan. "
            "Use ONLY row_uids from LINE_ITEMS and metric_keys from SUMMARY_KEYS. "
            "Set feasibility='ANSWERABLE' whenever the relevant rows/totals exist in LINE_ITEMS or FINANCIAL_SUMMARY "
            "(a footing discrepancy between calculated sum and printed total is an audit finding, NOT FALSE_PREMISE). "
            "For select_rows, supported args are: section, sl_no_list, sl_no_range, row_uids, exclude_row_uids, "
            "keyword_contains, account_code_prefix, account_code_prefixes, has_account_code, include_blanks, include_subtotals, "
            "exclude_exact_duplicates, min_amount, max_amount, strict_gt, strict_lt, only_blanks, only_explicit_zeros. "
            "To isolate ONLY the extra duplicate rows to reverse, use op='select_duplicate_excess_rows' with args={'direction': 'DEBIT'|'CREDIT'} "
            "(or metric_key='excess_duplicate_debits_total'); to compute deduplicated totals, pass exclude_exact_duplicates=true to select_rows. "
            "For reversed closing balance after duplicate removal, ALWAYS use get_summary_metric('adjusted_closing_balance_after_duplicate_reversal') "
            "or op='reverse_duplicate_impact' (reversing a duplicate DEBIT adds cash; reversing a duplicate CREDIT subtracts cash). "
            "For post-deduplication debit/credit ratios, ALWAYS use get_summary_metric('adjusted_total_debits') or get_summary_metric('adjusted_total_credits') as denominator. "
            "NEVER stop at select_rows alone—always chain sum_rows/count_rows/subtract/add/ratio_pct/get_summary_metric/pal_compute. "
            "Use ONLY exact 'section' values that appear in LINE_ITEMS (e.g. SCHEDULE, LINE_ITEM, INCOME, EXPENDITURE, DEBIT, CREDIT), or omit 'section' when summing all items. "
            "CRITICAL FOR POLICY_PARAMETERS: NEVER pass policy keys (like margin_pct, sanctioned_limit, drawn_balance, ctr_threshold, max_debtor_age_days) to get_summary_metric! "
            "Instead, whenever POLICY_PARAMETERS are present and you need margin/haircut, capping, or threshold comparisons, use op='pal_compute' with args={'step_ref': '<select_rows_step>', 'code': '<pure-Decimal Python assigning result=...>', 'label': '...'}. "
            "Inside `pal_compute` code: use `Decimal(...)`, `PARAMS['key']`, `ROWS` (list of dicts with `r['amount']`), and `STEPS['step_id']` (Decimal outputs of earlier steps). Never use floats or imports. "
            "Example PAL step: {\"step_id\":\"s3\",\"op\":\"pal_compute\",\"args\":{\"step_ref\":\"s1\",\"label\":\"Effective DP\",\"code\":\"elig=sum((r['amount'] for r in ROWS if r['amount']), Decimal('0.00'))\\nresult=min(elig*(Decimal('1')-PARAMS['margin_pct']/Decimal('100')), PARAMS['sanctioned_limit'])\"}}. "
            "Example steps: "
            "[{\"step_id\":\"s1\",\"op\":\"select_rows\",\"args\":{\"section\":\"EXPENDITURE\",\"include_subtotals\":false}},"
            "{\"step_id\":\"s2\",\"op\":\"sum_rows\",\"args\":{\"step_ref\":\"s1\"}},"
            "{\"step_id\":\"s3\",\"op\":\"get_summary_metric\",\"args\":{\"metric_key\":\"reported_total_debits\"}},"
            "{\"step_id\":\"s4\",\"op\":\"subtract\",\"args\":{\"left_ref\":\"s3\",\"right_ref\":\"s2\"}}]. "
            "NEVER compute numbers yourself."
        )
        compact_findings = [
            {"rule_id": f.get("rule_id"), "status": f.get("status"), "reason_code": f.get("reason_code")}
            for f in findings
        ]
        dup_info = DuplicateDetectionEngine.detect(doc)
        dedup_metrics = _compute_dedup_summary_metrics(doc, summary, dup_info)
        generic_summary = {k: summary.get(k) for k in ALLOWED_SUMMARY_KEYS if k in summary}
        generic_summary.update(dedup_metrics)
        generic_summary["excess_duplicate_row_uids"] = dup_info.get("excess_duplicate_row_uids")
        generic_summary["duplicate_groups"] = dup_info.get("duplicate_groups")
        doc_metadata = {
            "document_id": doc.document_id,
            "document_profile": doc.document_profile.value,
            "currency": doc.currency,
            "reported_opening_balance": format_money(doc.opening_balance, doc.currency),
            "reported_closing_balance": format_money(doc.reported_closing_balance, doc.currency),
            "reported_total_credits": format_money(doc.reported_total_credits, doc.currency),
            "reported_total_debits": format_money(doc.reported_total_debits, doc.currency),
        }
        user_p = (
            f"QUESTION: {question}\n"
            f"DOCUMENT_METADATA: {json.dumps(doc_metadata)}\n"
            f"POLICY_PARAMETERS: {json.dumps([p.model_dump() for p in (policy_ctx.parameters if policy_ctx else [])])}\n"
            f"FINANCIAL_SUMMARY: {json.dumps(generic_summary)}\n"
            f"SUMMARY_KEYS: {sorted(ALLOWED_SUMMARY_KEYS)}\n"
            f"AUDIT_FINDINGS: {json.dumps(compact_findings)}\n"
            f"LINE_ITEMS: {json.dumps(self._build_line_catalog(doc))}\n"
        )
        if repair_error:
            user_p += f"\nPREVIOUS_PLAN_ERROR (FIX THIS): {repair_error}\n"
        raw, _ = self._unpack_llm_response(self.llm_callable(sys_p, user_p, self._PLANNER_SCHEMA))
        if not raw:
            return None
        start, end = raw.find("{"), raw.rfind("}")
        if start == -1 or end <= start:
            return None
        return ZeroTrustQueryPlan.model_validate_json(raw[start : end + 1])

    def ask(self, document_id: str, question: str) -> Dict[str, Any]:
        qa_id = f"QA-{uuid.uuid4().hex[:10]}"
        doc = self.doc_repo.get_document(document_id)
        if doc is None:
            raise KeyError(f"Document '{document_id}' not found.")
        summary = self.fin_repo.get_current_summary(document_id) or {}
        audit_run = self.audit_repo.get_current_audit_run(document_id) or {}
        findings = self.audit_repo.get_current_findings(document_id)
        run_id = audit_run.get("audit_run_id")

        gate_errors = check_extraction_gate(doc, findings)
        if gate_errors:
            bundle = VerifiedExecutionBundle(
                document_id=doc.document_id,
                document_profile=doc.document_profile.value,
                feasibility="NOT_IN_EVIDENCE",
                missing_evidence=gate_errors,
            )
            plan = ZeroTrustQueryPlan(feasibility="NOT_IN_EVIDENCE", missing_evidence=gate_errors)
            answer_text = build_deterministic_fallback_report(bundle, findings)
            self.audit_repo.log_qa_audit(
                qa_id=qa_id,
                run_id=run_id,
                document_id=document_id,
                question=question,
                planner_json=plan.model_dump(mode="json"),
                execution_bundle_json=bundle.model_dump(mode="json"),
                verifier_status="NOT_IN_EVIDENCE",
                verifier_errors=gate_errors,
                model_name=self.model_name,
            )
            return {
                "qa_id": qa_id,
                "verifier_status": "NOT_IN_EVIDENCE",
                "verifier_errors": gate_errors,
                "answer": answer_text,
                "execution_bundle": bundle.model_dump(mode="json"),
                "planner": plan.model_dump(mode="json"),
            }

        # Stage 0.5: Typed Policy-Context Extraction
        policy_ctx = extract_policy_context(question, doc, llm_callable=None)

        # Stage 1: Plan
        plan: Optional[ZeroTrustQueryPlan] = None
        try:
            plan = self._plan_with_llm(question, doc, summary, findings, policy_ctx=policy_ctx)
        except Exception:
            plan = None
        if plan is None:
            plan = self._fallback_plan(question, doc, findings)

        # Stage 2: Pre-Validate (+ max 1 repair) & Execute
        val_errors = validate_query_plan(plan, doc, summary, question=question)
        if val_errors and self.llm_callable is not None:
            try:
                repaired = self._plan_with_llm(question, doc, summary, findings, repair_error="; ".join(val_errors), policy_ctx=policy_ctx)
                if repaired is not None:
                    plan = repaired
                    val_errors = validate_query_plan(plan, doc, summary, question=question)
            except Exception as exc:
                val_errors.append(str(exc))

        if val_errors:
            bundle = VerifiedExecutionBundle(
                document_id=doc.document_id,
                document_profile=doc.document_profile.value,
                feasibility="NOT_IN_EVIDENCE" if plan.feasibility == "NOT_IN_EVIDENCE" else "ANSWERABLE",
                missing_evidence=val_errors,
                policy_parameters=[p.model_dump() for p in policy_ctx.parameters],
                document_scale_label=policy_ctx.document_scale_label,
            )
            answer_text = build_deterministic_fallback_report(bundle, findings)
            self.audit_repo.log_qa_audit(
                qa_id=qa_id,
                run_id=run_id,
                document_id=document_id,
                question=question,
                planner_json=plan.model_dump(mode="json"),
                execution_bundle_json=bundle.model_dump(mode="json"),
                verifier_status="FALLBACK_DETERMINISTIC_ONLY",
                verifier_errors=["PLAN_VALIDATION_FAILED", *val_errors],
                model_name=self.model_name,
            )
            return {
                "qa_id": qa_id,
                "verifier_status": "FALLBACK_DETERMINISTIC_ONLY",
                "verifier_errors": ["PLAN_VALIDATION_FAILED", *val_errors],
                "answer": answer_text,
                "execution_bundle": bundle.model_dump(mode="json"),
                "planner": plan.model_dump(mode="json"),
            }

        bundle = execute_query_plan(plan, doc, summary, db_path=self.db.db_path, policy_ctx=policy_ctx)

        if bundle.feasibility == "NOT_IN_EVIDENCE":
            answer_text = build_deterministic_fallback_report(bundle, findings)
            self.audit_repo.log_qa_audit(
                qa_id=qa_id,
                run_id=run_id,
                document_id=document_id,
                question=question,
                planner_json=plan.model_dump(mode="json"),
                execution_bundle_json=bundle.model_dump(mode="json"),
                verifier_status="NOT_IN_EVIDENCE",
                verifier_errors=[],
                model_name=self.model_name,
            )
            return {
                "qa_id": qa_id,
                "verifier_status": "NOT_IN_EVIDENCE",
                "verifier_errors": [],
                "answer": answer_text,
                "execution_bundle": bundle.model_dump(mode="json"),
                "planner": plan.model_dump(mode="json"),
            }

        # Stage 3 & 4: Placeholder-Bound Synthesis + Post-Generation Verification Gate
        if self.llm_callable is None:
            answer_text = build_deterministic_fallback_report(bundle, findings)
            self.audit_repo.log_qa_audit(
                qa_id=qa_id,
                run_id=run_id,
                document_id=document_id,
                question=question,
                planner_json=plan.model_dump(mode="json"),
                execution_bundle_json=bundle.model_dump(mode="json"),
                verifier_status="FALLBACK_DETERMINISTIC_ONLY",
                verifier_errors=[],
                model_name="deterministic_only",
            )
            return {
                "qa_id": qa_id,
                "verifier_status": "FALLBACK_DETERMINISTIC_ONLY",
                "verifier_errors": [],
                "answer": answer_text,
                "execution_bundle": bundle.model_dump(mode="json"),
                "planner": plan.model_dump(mode="json"),
            }

        synth_sys = (
            "Write a concise, complete audit answer using ONLY {{M1}}, {{ROW_<uid>}}, or {{SUMMARY.<key>}} placeholders "
            "for EVERY number, percentage, and count. NEVER write raw calculated numbers. "
            "Do NOT output bloated 5-column Criteria/Condition/Cause/Effect/Recommendation tables; "
            "use compact bullet points or a concise summary table and finish every sentence."
        )
        synth_usr = (
            f"QUESTION: {question}\n"
            f"FEASIBILITY: {bundle.feasibility}\n"
            f"FALSE_PREMISE_NOTES: {bundle.false_premise_notes}\n"
            f"AVAILABLE_METRICS: {json.dumps([m.model_dump() for m in bundle.metrics])}\n"
            f"EVIDENCE_ROWS: {json.dumps(bundle.evidence_rows)}\n"
            f"AUDIT_STATUS: {audit_run.get('overall_audit_status')}\n"
        )

        ver_status = "VERIFIED_PASS"
        ver_errors: List[str] = []
        final_prose = ""

        for attempt in range(2):
            prompt_txt = synth_usr if attempt == 0 else (
                f"{synth_usr}\nPREVIOUS_VERIFICATION_ERRORS (FIX IMMEDIATELY): {ver_errors}"
            )
            raw_prose, finish_reason = self._unpack_llm_response(self.llm_callable(synth_sys, prompt_txt, None))
            # Support structured AuditClaimsResponse JSON if emitted by Stage 3
            s_j, e_j = raw_prose.find("{"), raw_prose.rfind("}")
            parsed_claims: Optional[AuditClaimsResponse] = None
            if raw_prose.lstrip().startswith("{") and s_j != -1 and e_j > s_j:
                try:
                    parsed_claims = AuditClaimsResponse.model_validate_json(raw_prose[s_j : e_j + 1])
                except Exception:
                    parsed_claims = None

            if parsed_claims is not None:
                ver_errors = validate_audit_claims(
                    parsed_claims,
                    bundle,
                    doc,
                    summary,
                    audit_run=audit_run,
                    findings=findings,
                    question=question,
                )
                if not ver_errors:
                    final_prose = (
                        render_markdown_from_bundle(bundle, findings, audit_run=audit_run, currency=doc.currency)
                        + "\n\n"
                        + render_verified_claims_markdown(parsed_claims, bundle)
                    )
                    ver_status = "VERIFIED_PASS" if attempt == 0 else "REPAIRED_PASS"
                    break
            else:
                resolved_prose, res_errs = resolve_placeholders(raw_prose, bundle, doc, summary)
                ver_errors = res_errs + verify_generated_prose(
                    resolved_prose,
                    bundle,
                    doc,
                    summary,
                    audit_run=audit_run,
                    findings=findings,
                    finish_reason=finish_reason,
                    question=question,
                )
                if not ver_errors and resolved_prose.strip():
                    final_prose = resolved_prose.strip()
                    ver_status = "VERIFIED_PASS" if attempt == 0 else "REPAIRED_PASS"
                    break
        else:
            ver_status = "FALLBACK_DETERMINISTIC_ONLY"
            final_prose = build_deterministic_fallback_report(bundle, findings)

        self.audit_repo.log_qa_audit(
            qa_id=qa_id,
            run_id=run_id,
            document_id=document_id,
            question=question,
            planner_json=plan.model_dump(mode="json"),
            execution_bundle_json=bundle.model_dump(mode="json"),
            verifier_status=ver_status,
            verifier_errors=ver_errors,
            model_name=self.model_name,
        )
        return {
            "qa_id": qa_id,
            "verifier_status": ver_status,
            "verifier_errors": ver_errors,
            "answer": final_prose,
            "execution_bundle": bundle.model_dump(mode="json"),
            "planner": plan.model_dump(mode="json"),
        }

    def stream_ask(
        self,
        document_id: str,
        question: str,
        stream_callable: Optional[Callable[[str, str], Iterator[Dict[str, Any]]]] = None,
    ):
        """
        Yield SSE-ready events for Stages 1-4 of ZeroTrustQAPipeline:
          - {"event": "status", "data": {"message": ...}}
          - {"event": "thinking", "data": {"delta": ...}}
          - {"event": "delta", "data": {"delta": ...}}
          - {"event": "replace", "data": {"answer": ...}}
          - {"event": "done", "data": {...}}
        """
        qa_id = f"QA-{uuid.uuid4().hex[:10]}"
        doc = self.doc_repo.get_document(document_id)
        if doc is None:
            raise KeyError(f"Document '{document_id}' not found.")
        summary = self.fin_repo.get_current_summary(document_id) or {}
        audit_run = self.audit_repo.get_current_audit_run(document_id) or {}
        findings = self.audit_repo.get_current_findings(document_id)
        run_id = audit_run.get("audit_run_id")

        gate_errors = check_extraction_gate(doc, findings)
        if gate_errors:
            bundle = VerifiedExecutionBundle(
                document_id=doc.document_id,
                document_profile=doc.document_profile.value,
                feasibility="NOT_IN_EVIDENCE",
                missing_evidence=gate_errors,
            )
            plan = ZeroTrustQueryPlan(feasibility="NOT_IN_EVIDENCE", missing_evidence=gate_errors)
            answer_text = build_deterministic_fallback_report(bundle, findings)
            self.audit_repo.log_qa_audit(
                qa_id=qa_id, run_id=run_id, document_id=document_id, question=question,
                planner_json=plan.model_dump(mode="json"),
                execution_bundle_json=bundle.model_dump(mode="json"),
                verifier_status="NOT_IN_EVIDENCE",
                verifier_errors=gate_errors,
                model_name=self.model_name,
            )
            yield {"event": "delta", "data": {"delta": answer_text}}
            yield {"event": "done", "data": {
                "qa_id": qa_id, "document_id": document_id,
                "verifier_status": "NOT_IN_EVIDENCE", "verifier_errors": gate_errors,
                "answer": answer_text,
                "execution_bundle": bundle.model_dump(mode="json"),
                "planner": plan.model_dump(mode="json"),
            }}
            return

        policy_ctx = extract_policy_context(question, doc, llm_callable=None)

        yield {"event": "status", "data": {"message": "Planning deterministic query..."}}
        plan: Optional[ZeroTrustQueryPlan] = None
        try:
            plan = self._plan_with_llm(question, doc, summary, findings, policy_ctx=policy_ctx)
        except Exception:
            plan = None
        if plan is None:
            plan = self._fallback_plan(question, doc, findings)

        val_errors = validate_query_plan(plan, doc, summary, question=question)
        if val_errors and self.llm_callable is not None:
            try:
                repaired = self._plan_with_llm(question, doc, summary, findings, repair_error="; ".join(val_errors), policy_ctx=policy_ctx)
                if repaired is not None:
                    plan = repaired
                    val_errors = validate_query_plan(plan, doc, summary, question=question)
            except Exception as exc:
                val_errors.append(str(exc))

        if val_errors:
            bundle = VerifiedExecutionBundle(
                document_id=doc.document_id,
                document_profile=doc.document_profile.value,
                feasibility="NOT_IN_EVIDENCE" if plan.feasibility == "NOT_IN_EVIDENCE" else "ANSWERABLE",
                missing_evidence=val_errors,
            )
            answer_text = build_deterministic_fallback_report(bundle, findings)
            self.audit_repo.log_qa_audit(
                qa_id=qa_id, run_id=run_id, document_id=document_id, question=question,
                planner_json=plan.model_dump(mode="json"),
                execution_bundle_json=bundle.model_dump(mode="json"),
                verifier_status="FALLBACK_DETERMINISTIC_ONLY",
                verifier_errors=["PLAN_VALIDATION_FAILED", *val_errors],
                model_name=self.model_name,
            )
            yield {"event": "delta", "data": {"delta": answer_text}}
            yield {"event": "done", "data": {
                "qa_id": qa_id, "document_id": document_id,
                "verification_status": "FALLBACK_DETERMINISTIC_ONLY",
                "verifier_errors": ["PLAN_VALIDATION_FAILED", *val_errors],
                "result_status": audit_run.get("overall_audit_status", "FAIL"),
                "answer": answer_text,
                "stored_data": {
                    "verification_status": "FALLBACK_DETERMINISTIC_ONLY",
                    "query_plan": plan.model_dump(mode="json"),
                    "verified_execution_bundle": bundle.model_dump(mode="json"),
                    "matched_line_items": [],
                },
            }}
            return

        bundle = execute_query_plan(plan, doc, summary, db_path=self.db.db_path, policy_ctx=policy_ctx)
        if bundle.feasibility == "NOT_IN_EVIDENCE" or stream_callable is None:
            v_stat = "NOT_IN_EVIDENCE" if bundle.feasibility == "NOT_IN_EVIDENCE" else "FALLBACK_DETERMINISTIC_ONLY"
            answer_text = build_deterministic_fallback_report(bundle, findings)
            self.audit_repo.log_qa_audit(
                qa_id=qa_id, run_id=run_id, document_id=document_id, question=question,
                planner_json=plan.model_dump(mode="json"),
                execution_bundle_json=bundle.model_dump(mode="json"),
                verifier_status=v_stat, verifier_errors=[],
                model_name=self.model_name if stream_callable else "deterministic_only",
            )
            yield {"event": "delta", "data": {"delta": answer_text}}
            yield {"event": "done", "data": {
                "qa_id": qa_id, "document_id": document_id,
                "verification_status": v_stat, "verifier_errors": [],
                "result_status": audit_run.get("overall_audit_status", "FAIL"),
                "answer": answer_text,
                "stored_data": {
                    "verification_status": v_stat,
                    "query_plan": plan.model_dump(mode="json"),
                    "verified_execution_bundle": bundle.model_dump(mode="json"),
                    "matched_line_items": bundle.evidence_rows,
                },
            }}
            return

        synth_sys = (
            "Write a clean, well-structured audit answer with Markdown headings, a summary table if helpful, "
            "and concise findings using ONLY {{M1}}, {{ROW_<uid>}}, or {{SUMMARY.<key>}} placeholders "
            "for EVERY number, percentage, and count. NEVER write raw calculated numbers. Finish every sentence."
        )
        synth_usr = (
            f"QUESTION: {question}\n"
            f"FEASIBILITY: {bundle.feasibility}\n"
            f"FALSE_PREMISE_NOTES: {bundle.false_premise_notes}\n"
            f"AVAILABLE_METRICS: {json.dumps([m.model_dump() for m in bundle.metrics])}\n"
            f"EVIDENCE_ROWS: {json.dumps(bundle.evidence_rows)}\n"
            f"AUDIT_STATUS: {audit_run.get('overall_audit_status')}\n"
        )

        yield {"event": "status", "data": {"message": "Streaming verified explanation..."}}
        raw_parts: List[str] = []
        reasoning_parts: List[str] = []
        ph_buf = ""
        finish_reason: Optional[str] = None

        for chunk in stream_callable(synth_sys, synth_usr):
            ctype = chunk.get("type")
            if ctype == "reasoning":
                d = chunk.get("delta") or ""
                if d:
                    reasoning_parts.append(d)
                    yield {"event": "thinking", "data": {"delta": d}}
            elif ctype == "content":
                d = chunk.get("delta") or ""
                if not d:
                    continue
                raw_parts.append(d)
                buf = ph_buf + d
                ph_buf = ""
                # Hold back incomplete {{...}} placeholder across token boundaries
                open_idx = buf.rfind("{{")
                close_idx = buf.rfind("}}")
                if open_idx != -1 and open_idx > close_idx:
                    emit_part, ph_buf = buf[:open_idx], buf[open_idx:]
                elif buf.endswith("{"):
                    emit_part, ph_buf = buf[:-1], "{"
                else:
                    emit_part = buf
                if emit_part:
                    resolved_part, _ = resolve_placeholders(emit_part, bundle, doc, summary)
                    yield {"event": "delta", "data": {"delta": resolved_part}}
            elif ctype == "done":
                finish_reason = chunk.get("finish_reason")

        if ph_buf:
            resolved_tail, _ = resolve_placeholders(ph_buf, bundle, doc, summary)
            yield {"event": "delta", "data": {"delta": resolved_tail}}

        full_raw = "".join(raw_parts)
        resolved_full, res_errs = resolve_placeholders(full_raw, bundle, doc, summary)
        ver_errors = res_errs + verify_generated_prose(
            resolved_full, bundle, doc, summary,
            audit_run=audit_run, findings=findings,
            finish_reason=finish_reason, question=question,
        )
        if not ver_errors and resolved_full.strip():
            ver_status = "VERIFIED_PASS"
            final_prose = resolved_full.strip()
        else:
            ver_status = "FALLBACK_DETERMINISTIC_ONLY"
            final_prose = build_deterministic_fallback_report(bundle, findings)
            yield {"event": "replace", "data": {"answer": final_prose}}

        self.audit_repo.log_qa_audit(
            qa_id=qa_id, run_id=run_id, document_id=document_id, question=question,
            planner_json=plan.model_dump(mode="json"),
            execution_bundle_json=bundle.model_dump(mode="json"),
            verifier_status=ver_status, verifier_errors=ver_errors,
            model_name=self.model_name,
        )
        yield {"event": "done", "data": {
            "qa_id": qa_id,
            "document_id": document_id,
            "verification_status": ver_status,
            "verifier_errors": ver_errors,
            "result_status": audit_run.get("overall_audit_status", "FAIL"),
            "answer": final_prose,
            "reasoning": "".join(reasoning_parts) or None,
            "stored_data": {
                "verification_status": ver_status,
                "query_plan": plan.model_dump(mode="json"),
                "verified_execution_bundle": bundle.model_dump(mode="json"),
                "matched_line_items": bundle.evidence_rows,
            },
        }}

