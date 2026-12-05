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
from typing import Any, Callable, Dict, List, Literal, Optional, Set, Tuple

from pydantic import BaseModel, Field

from schemas.document import AuditStatus, DocumentProfile, FinancialDocument
from schemas.money import format_money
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
}


class PlanStep(BaseModel):
    step_id: str
    op: Literal[
        "select_rows",
        "sum_rows",
        "count_rows",
        "get_row_amount",
        "get_summary_metric",
        "subtract",
        "add",
        "ratio_pct",
        "group_sum",
        "find_exact_matches",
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


class VerifiedExecutionBundle(BaseModel):
    document_id: str
    document_profile: str
    feasibility: str
    missing_evidence: List[str] = Field(default_factory=list)
    false_premise_notes: List[str] = Field(default_factory=list)
    metrics: List[VerifiedMetric] = Field(default_factory=list)
    evidence_rows: List[Dict[str, Any]] = Field(default_factory=list)
    source_row_uids: List[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Stage 2: Pre-Validator & Pure Decimal Executor
# ---------------------------------------------------------------------------

_ROW_REF_RE = re.compile(r"\b(income|expenditure|receipt|payment)\s*(?:item\s*)?#?\s*(\d+)\b", flags=re.IGNORECASE)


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
            for uid in req_uids:
                if uid not in valid_uids:
                    errors.append(f"Step '{step.step_id}': unknown row_uid '{uid}'.")
                if uid in subtotal_uids:
                    errors.append(f"Step '{step.step_id}': subtotal row '{uid}' cannot be selected.")
            if req_uids and not [u for u in req_uids if u in valid_uids]:
                errors.append(f"Step '{step.step_id}': explicit row_uids matched 0 rows.")
        elif step.op == "get_summary_metric":
            key = str(args.get("metric_key") or "")
            if key not in ALLOWED_SUMMARY_KEYS:
                errors.append(f"Step '{step.step_id}': unknown summary metric_key '{key}'.")
        elif step.op in {"sum_rows", "count_rows", "group_sum"}:
            ref = str(args.get("step_ref") or "")
            if ref not in defined_steps:
                errors.append(f"Step '{step.step_id}': unknown step_ref '{ref}'.")
        elif step.op in {"subtract", "add", "ratio_pct"}:
            lref = str(args.get("left_ref") or args.get("numerator_ref") or "")
            rref = str(args.get("right_ref") or args.get("denominator_ref") or "")
            if lref not in defined_steps:
                errors.append(f"Step '{step.step_id}': unknown left_ref '{lref}'.")
            if rref not in defined_steps:
                errors.append(f"Step '{step.step_id}': unknown right_ref '{rref}'.")

        defined_steps.add(step.step_id)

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
) -> VerifiedExecutionBundle:
    """Execute a validated QueryPlan purely in Python Decimal."""
    row_by_uid = {(t.row_uid or t.transaction_id): t for t in doc.transactions}
    step_values: Dict[str, Any] = {}
    step_uids: Dict[str, List[str]] = {}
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
            has_acct_code = args.get("has_account_code")
            include_blanks = bool(args.get("include_blanks", False))
            include_subtotals = bool(args.get("include_subtotals", False))

            matched = []
            for t in doc.transactions:
                if t.is_subtotal_row and not include_subtotals:
                    continue
                uid = t.row_uid or t.transaction_id
                if uid in excl_uids:
                    continue
                if req_uids and uid not in req_uids:
                    continue
                if sec and t.section.upper() != sec:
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
                if has_acct_code is True and not t.account_code:
                    continue
                if has_acct_code is False and t.account_code is not None:
                    continue
                if kw and kw not in (t.description or "").lower():
                    continue
                if not include_blanks and t.is_blank_amount:
                    continue
                matched.append(t)
                _add_ev(t)

            step_values[step.step_id] = matched
            step_uids[step.step_id] = [t.row_uid or t.transaction_id for t in matched]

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
            token = f"M{m_idx}"
            m_idx += 1
            metrics.append(VerifiedMetric(
                token=token,
                step_id=step.step_id,
                value=str(total.quantize(Q2, rounding=ROUND_HALF_UP)),
                formatted=format_money(total, doc.currency) or "0.00",
                formula=f"SUM({', '.join(uids) or '0 rows'}) = {format_money(total, doc.currency)}",
                source_row_uids=uids,
            ))

        elif op == "count_rows":
            rows = step_values.get(args["step_ref"], [])
            cnt = Decimal(len(rows))
            uids = [t.row_uid or t.transaction_id for t in rows]
            step_values[step.step_id] = cnt
            step_uids[step.step_id] = uids
            token = f"M{m_idx}"
            m_idx += 1
            metrics.append(VerifiedMetric(
                token=token,
                step_id=step.step_id,
                value=str(int(cnt)),
                formatted=str(int(cnt)),
                formula=f"COUNT({args['step_ref']}) = {int(cnt)}",
                source_row_uids=uids,
            ))

        elif op == "get_row_amount":
            t = row_by_uid[args["row_uid"]]
            _add_ev(t)
            amt = _row_numeric_amount(t) or Decimal("0.00")
            uid = t.row_uid or t.transaction_id
            step_values[step.step_id] = amt
            step_uids[step.step_id] = [uid]
            token = f"M{m_idx}"
            m_idx += 1
            metrics.append(VerifiedMetric(
                token=token,
                step_id=step.step_id,
                value=str(amt.quantize(Q2, rounding=ROUND_HALF_UP)),
                formatted=format_money(amt, doc.currency) or "0.00",
                formula=f"ROW({uid}: {t.description}) = {format_money(amt, doc.currency)}",
                source_row_uids=[uid],
            ))

        elif op == "get_summary_metric":
            key = args["metric_key"]
            raw_v = summary.get(key)
            val = Decimal(str(raw_v)) if raw_v is not None else Decimal("0.00")
            step_values[step.step_id] = val
            step_uids[step.step_id] = []
            token = f"M{m_idx}"
            m_idx += 1
            metrics.append(VerifiedMetric(
                token=token,
                step_id=step.step_id,
                value=str(val.quantize(Q2, rounding=ROUND_HALF_UP)) if "." in str(val) else str(val),
                formatted=str(raw_v if raw_v is not None else "0.00"),
                formula=f"SUMMARY.{key} = {raw_v}",
                source_row_uids=[],
            ))

        elif op in {"subtract", "add"}:
            l_val: Decimal = step_values[args["left_ref"]]
            r_val: Decimal = step_values[args["right_ref"]]
            res = (l_val - r_val) if op == "subtract" else (l_val + r_val)
            uids = list(dict.fromkeys(step_uids.get(args["left_ref"], []) + step_uids.get(args["right_ref"], [])))
            step_values[step.step_id] = res
            step_uids[step.step_id] = uids
            sym = "-" if op == "subtract" else "+"
            token = f"M{m_idx}"
            m_idx += 1
            metrics.append(VerifiedMetric(
                token=token,
                step_id=step.step_id,
                value=str(res.quantize(Q2, rounding=ROUND_HALF_UP)),
                formatted=format_money(res, doc.currency) or "0.00",
                formula=f"{format_money(l_val, doc.currency)} {sym} {format_money(r_val, doc.currency)} = {format_money(res, doc.currency)}",
                source_row_uids=uids,
            ))

        elif op == "ratio_pct":
            num: Decimal = step_values[args["numerator_ref"]]
            den: Decimal = step_values[args["denominator_ref"]]
            pct = ((num / den) * HUNDRED).quantize(Q2, rounding=ROUND_HALF_UP) if den != Decimal("0") else Decimal("0.00")
            uids = list(dict.fromkeys(step_uids.get(args["numerator_ref"], []) + step_uids.get(args["denominator_ref"], [])))
            step_values[step.step_id] = pct
            step_uids[step.step_id] = uids
            token = f"M{m_idx}"
            m_idx += 1
            metrics.append(VerifiedMetric(
                token=token,
                step_id=step.step_id,
                value=str(pct),
                formatted=f"{pct}%",
                formula=f"({format_money(num, doc.currency)} / {format_money(den, doc.currency)}) * 100 = {pct}%",
                source_row_uids=uids,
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

    return VerifiedExecutionBundle(
        document_id=doc.document_id,
        document_profile=doc.document_profile.value,
        feasibility=plan.feasibility,
        missing_evidence=plan.missing_evidence,
        false_premise_notes=plan.false_premise_notes,
        metrics=metrics,
        evidence_rows=evidence_rows,
        source_row_uids=list(seen_ev_uids),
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
    for k, v in summary.items():
        if v is not None:
            token_map[f"SUMMARY.{k}"] = str(v)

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
    cleaned = re.sub(r"[₹$€£,%\s]", "", s or "")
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
) -> List[str]:
    """
    Stage 4 Post-Generation Verification Gate:
      1. No unresolved {{...}} placeholders
      2. Strict Numeric Grounding Check
      3. Programmatic Equation Verifier (Decimal, tolerance 0.01)
      4. Verdict Consistency Check
    """
    errors: List[str] = []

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

    for match in _NUMBER_IN_PROSE_RE.finditer(prose):
        tok = match.group(0).strip()
        nv = _norm_num_str(tok)
        if nv is None:
            continue
        # Allow small integer step/list numbers <= 20
        if nv == int(nv) and Decimal("1") <= nv <= Decimal("20") and "." not in tok and "%" not in tok:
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

    return errors


def build_deterministic_fallback_report(
    bundle: VerifiedExecutionBundle,
    findings: List[Dict[str, Any]],
) -> str:
    """Fail-closed pure-Python report rendered directly from VerifiedExecutionBundle."""
    lines: List[str] = [f"**Deterministic Audit Report ({bundle.document_id} · {bundle.document_profile})**"]
    if bundle.feasibility == "NOT_IN_EVIDENCE":
        lines.append(f"Status: NOT_IN_EVIDENCE — Missing required evidence: {', '.join(bundle.missing_evidence)}.")
        return "\n".join(lines)
    if bundle.false_premise_notes:
        lines.append(f"False-Premise Notice: {' '.join(bundle.false_premise_notes)}")
    if bundle.metrics:
        lines.append("Verified Computations:")
        for m in bundle.metrics:
            lines.append(f"- [{m.token}] {m.formula}")
    for f in findings:
        if f.get("status") in {"FAIL", "REVIEW"}:
            var_note = f" (variance={json.dumps(f.get('variance'))})" if f.get("variance") else ""
            lines.append(f"- [{f.get('rule_id')} — {f.get('status')}] {f.get('summary')}{var_note}")
    return "\n".join(lines)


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
        llm_callable: Optional[Callable[[str, str, Optional[Dict[str, Any]]], str]] = None,
        model_name: str = "Ministral-3-14B-Reasoning-2512-Q4_K_M",
    ) -> None:
        self.db = db
        self.doc_repo = DocumentRepository(db)
        self.fin_repo = FinancialRepository(db)
        self.audit_repo = AuditRepository(db)
        self.llm_callable = llm_callable
        self.model_name = model_name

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
        return ZeroTrustQueryPlan(
            feasibility="ANSWERABLE",
            steps=[
                PlanStep(step_id="s1", op="get_summary_metric", args={"metric_key": "total_credits"}),
                PlanStep(step_id="s2", op="get_summary_metric", args={"metric_key": "total_debits"}),
                PlanStep(step_id="s3", op="get_summary_metric", args={"metric_key": "calculated_net_movement"}),
            ],
        )

    def _plan_with_llm(
        self,
        question: str,
        doc: FinancialDocument,
        summary: Dict[str, Any],
        findings: List[Dict[str, Any]],
        repair_error: Optional[str] = None,
    ) -> Optional[ZeroTrustQueryPlan]:
        if self.llm_callable is None:
            return None
        sys_p = (
            "You are a zero-trust BFSI Query Planner. Output ONLY valid JSON matching ZeroTrustQueryPlan. "
            "Use ONLY row_uids from LINE_ITEM_CATALOG and metric_keys from ALLOWED_SUMMARY_KEYS. "
            "NEVER compute numbers yourself."
        )
        compact_findings = [
            {"rule_id": f.get("rule_id"), "status": f.get("status"), "reason_code": f.get("reason_code")}
            for f in findings
        ]
        generic_summary = {k: summary.get(k) for k in ALLOWED_SUMMARY_KEYS if k in summary}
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
            f"FINANCIAL_SUMMARY: {json.dumps(generic_summary)}\n"
            f"SUMMARY_KEYS: {sorted(ALLOWED_SUMMARY_KEYS)}\n"
            f"AUDIT_FINDINGS: {json.dumps(compact_findings)}\n"
            f"LINE_ITEMS: {json.dumps(self._build_line_catalog(doc))}\n"
        )
        if repair_error:
            user_p += f"\nPREVIOUS_PLAN_ERROR (FIX THIS): {repair_error}\n"
        raw = self.llm_callable(sys_p, user_p, self._PLANNER_SCHEMA)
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

        # Stage 1: Plan
        plan: Optional[ZeroTrustQueryPlan] = None
        try:
            plan = self._plan_with_llm(question, doc, summary, findings)
        except Exception:
            plan = None
        if plan is None:
            plan = self._fallback_plan(question, doc, findings)

        # Stage 2: Pre-Validate (+ max 1 repair) & Execute
        val_errors = validate_query_plan(plan, doc, summary, question=question)
        if val_errors and self.llm_callable is not None:
            try:
                repaired = self._plan_with_llm(question, doc, summary, findings, repair_error="; ".join(val_errors))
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

        bundle = execute_query_plan(plan, doc, summary)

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
            "Write a concise audit answer using ONLY {{M1}}, {{ROW_<uid>}}, or {{SUMMARY.<key>}} placeholders "
            "for EVERY number, percentage, and count. NEVER write raw calculated numbers."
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
            raw_prose = self.llm_callable(synth_sys, prompt_txt, None) or ""
            resolved_prose, res_errs = resolve_placeholders(raw_prose, bundle, doc, summary)
            ver_errors = res_errs + verify_generated_prose(
                resolved_prose, bundle, doc, summary, audit_run=audit_run, findings=findings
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

