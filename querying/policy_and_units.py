"""
Phase 2: Dimensional Typing (`FinancialQuantity`) & Stage 0.5 Policy-Context Extractor.

Ensures:
  - Monetary, percentage, day-count, and row-count values never mix blindly.
  - Scale exponents (0=raw, 3=thousands, 5=lakhs, 6=millions, 7=crores) are explicit.
  - External prompt policy inputs (margin %, age cutoffs, CTR thresholds, sanctioned limits)
    are parsed into a typed `AuditPolicyContext` (`PARAMS.*`) before planning.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any, Callable, Dict, List, Literal, Optional, Tuple

from pydantic import BaseModel, Field

from schemas.normalizer import detect_currency_symbol, normalize_numeric_string


class UnitMismatchError(ValueError):
    """Raised when arithmetic attempts to combine incompatible dimensions or currencies."""


QuantityKind = Literal["CURRENCY", "PERCENT", "DAYS", "COUNT"]

_SCALE_LABELS: Dict[int, str] = {
    0: "raw",
    3: "thousands",
    5: "lakhs",
    6: "millions",
    7: "crores",
}


@dataclass(frozen=True)
class FinancialQuantity:
    """Dimensionally typed numeric quantity for zero-trust Decimal arithmetic."""

    value: Decimal
    currency: str = "NONE"
    scale_exp: int = 0
    kind: QuantityKind = "CURRENCY"

    @property
    def scale_label(self) -> str:
        return _SCALE_LABELS.get(self.scale_exp, f"10^{self.scale_exp}")

    def rescale(self, target_exp: int) -> "FinancialQuantity":
        if self.scale_exp == target_exp:
            return self
        if self.kind != "CURRENCY":
            raise UnitMismatchError(f"Cannot rescale non-currency quantity of kind '{self.kind}'.")
        factor = Decimal(10) ** (self.scale_exp - target_exp)
        return FinancialQuantity(
            value=self.value * factor,
            currency=self.currency,
            scale_exp=target_exp,
            kind=self.kind,
        )

    def _align_with(self, other: "FinancialQuantity") -> Tuple["FinancialQuantity", "FinancialQuantity"]:
        if self.kind != other.kind:
            raise UnitMismatchError(f"Cannot combine '{self.kind}' with '{other.kind}'.")
        if self.kind == "CURRENCY":
            c1 = (self.currency or "NONE").upper()
            c2 = (other.currency or "NONE").upper()
            if c1 != "NONE" and c2 != "NONE" and c1 != c2:
                raise UnitMismatchError(f"Currency mismatch: '{c1}' vs '{c2}'.")
            eff_curr = c1 if c1 != "NONE" else c2
            target_exp = min(self.scale_exp, other.scale_exp)
            q1 = FinancialQuantity(self.value, eff_curr, self.scale_exp, self.kind).rescale(target_exp)
            q2 = FinancialQuantity(other.value, eff_curr, other.scale_exp, other.kind).rescale(target_exp)
            return q1, q2
        return self, other

    def add(self, other: "FinancialQuantity") -> "FinancialQuantity":
        q1, q2 = self._align_with(other)
        return FinancialQuantity(q1.value + q2.value, q1.currency, q1.scale_exp, q1.kind)

    def subtract(self, other: "FinancialQuantity") -> "FinancialQuantity":
        q1, q2 = self._align_with(other)
        return FinancialQuantity(q1.value - q2.value, q1.currency, q1.scale_exp, q1.kind)


def detect_document_scale(doc: Any) -> Tuple[int, str]:
    """
    Detect declared reporting scale from document metadata/descriptions without mutating stored numbers.
    Returns (scale_exp, scale_label).
    """
    chunks: List[str] = [
        str(getattr(doc, "statement_period", "") or ""),
        str(getattr(doc, "account_reference", "") or ""),
        str(getattr(doc, "source_filename", "") or ""),
        json.dumps(getattr(doc, "metadata", {}) or {}, default=str),
    ]
    for t in (getattr(doc, "transactions", None) or [])[:10]:
        chunks.append(str(getattr(t, "description", "") or ""))
    blob = " ".join(chunks).lower()

    if re.search(r"(?:\b(?:eur|usd|inr|gbp)\s+millions?\b|\$\s*in\s+millions?\b|\bin\s+millions?\b)", blob):
        return 6, "millions"
    if re.search(r"(?:\$\s*in\s+thousands?\b|\bin\s+thousands?\b|\b000s\b)", blob):
        return 3, "thousands"
    if re.search(r"\bin\s+crores?\b", blob):
        return 7, "crores"
    if re.search(r"\bin\s+lakhs?\b", blob):
        return 5, "lakhs"
    return 0, "raw"


class PolicyParameter(BaseModel):
    key: str
    value: str
    kind: QuantityKind = "CURRENCY"
    currency: str = "NONE"
    scale_exp: int = 0
    source_quote: str = ""
    scale_note: Optional[str] = None


class AuditPolicyContext(BaseModel):
    parameters: List[PolicyParameter] = Field(default_factory=list)
    document_scale_exp: int = 0
    document_scale_label: str = "raw"

    def to_params_dict(self) -> Dict[str, Decimal]:
        out: Dict[str, Decimal] = {}
        for p in self.parameters:
            try:
                out[p.key] = Decimal(p.value)
            except InvalidOperation:
                continue
        return out

    def to_quantities_dict(self) -> Dict[str, FinancialQuantity]:
        out: Dict[str, FinancialQuantity] = {}
        for p in self.parameters:
            try:
                out[p.key] = FinancialQuantity(
                    value=Decimal(p.value),
                    currency=p.currency,
                    scale_exp=p.scale_exp,
                    kind=p.kind,
                )
            except InvalidOperation:
                continue
        return out


_POLICY_PATTERNS: List[Tuple[str, QuantityKind, re.Pattern[str]]] = [
    (
        "margin_pct",
        "PERCENT",
        re.compile(
            r"(\d+(?:[.,]\d+)?)\s*%\s*(?:uniform\s+)?(?:margin|haircut)\b|"
            r"\b(?:margin|haircut)\s*(?:of|=|:)?\s*(\d+(?:[.,]\d+)?)\s*%",
            re.IGNORECASE,
        ),
    ),
    (
        "max_debtor_age_days",
        "DAYS",
        re.compile(
            r"(?:debtors?|receivables?|aged?)\s*(?:aged\s*)?(?:>|over|more\s+than)\s*(\d+)\s*days",
            re.IGNORECASE,
        ),
    ),
    (
        "aging_threshold_days",
        "DAYS",
        re.compile(
            r"(?:aged|aging|outstanding)\s*(?:\(\s*)?(?:>|over|more\s+than)\s*(\d+)\s*days",
            re.IGNORECASE,
        ),
    ),
    (
        "rolling_window_days",
        "DAYS",
        re.compile(
            r"(?:rolling|within)\s*(\d+)[\s\-]+day",
            re.IGNORECASE,
        ),
    ),
    (
        "dpd_days",
        "DAYS",
        re.compile(
            r"\b(\d+)\s*(?:dpd|days\s+past\s+due)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "sanctioned_limit",
        "CURRENCY",
        re.compile(
            r"sanctioned\s+limit\s*(?:of|=|:)?\s*([₹$€£]?\s*[\d,.\s]+)",
            re.IGNORECASE,
        ),
    ),
    (
        "drawn_balance",
        "CURRENCY",
        re.compile(
            r"(?:drawn\s+balance|current\s+drawn)\s*(?:of|=|:)?\s*([₹$€£]?\s*[\d,.\s]+)",
            re.IGNORECASE,
        ),
    ),
    (
        "insurance_cover",
        "CURRENCY",
        re.compile(
            r"insurance\s+(?:cover|cap|policy)\s*(?:of|=|:)?\s*([₹$€£]?\s*[\d,.\s]+)",
            re.IGNORECASE,
        ),
    ),
    (
        "ctr_threshold",
        "CURRENCY",
        re.compile(
            r"ctr\s+threshold\s*(?:\([^)]*\))?\s*[:=]?\s*\(?\s*((?:INR|USD|EUR|GBP|[₹$€£])?\s*[\d,.]+)",
            re.IGNORECASE,
        ),
    ),
    (
        "required_dscr",
        "COUNT",
        re.compile(
            r"required\s+dscr\s*(?:of|=|:)?\s*(\d+(?:\.\d+)?)",
            re.IGNORECASE,
        ),
    ),
]


def extract_policy_context_deterministic(
    question: str,
    default_currency: str = "",
    default_scale_exp: int = 0,
    default_scale_label: str = "raw",
) -> AuditPolicyContext:
    """Deterministically parse explicit numeric policy parameters from prompt text."""
    q = question or ""
    params: List[PolicyParameter] = []
    seen_keys = set()

    # Check if question itself specifies scale (e.g. "$ in thousands")
    q_low = q.lower()
    q_scale_exp = default_scale_exp
    q_scale_label = default_scale_label
    scale_inherited = False
    if re.search(r"(?:\$\s*in\s+thousands?\b|\bin\s+thousands?\b)", q_low):
        q_scale_exp, q_scale_label = 3, "thousands"
    elif re.search(r"(?:\$\s*in\s+millions?\b|\bin\s+millions?\b|\beur\s+millions?\b)", q_low):
        q_scale_exp, q_scale_label = 6, "millions"
    elif re.search(r"\bin\s+lakhs?\b", q_low):
        q_scale_exp, q_scale_label = 5, "lakhs"
    elif re.search(r"\bin\s+crores?\b", q_low):
        q_scale_exp, q_scale_label = 7, "crores"
    elif default_scale_exp != 0:
        scale_inherited = True

    for key, kind, pat in _POLICY_PATTERNS:
        if key in seen_keys:
            continue
        m = pat.search(q)
        if not m:
            continue
        raw_val = next((g for g in m.groups() if g is not None), "").strip()
        if not raw_val:
            continue
        cleaned, _ = normalize_numeric_string(raw_val)
        cleaned = cleaned.rstrip(".")
        try:
            dec = Decimal(cleaned)
        except InvalidOperation:
            continue
        curr = "NONE"
        scale = 0
        note = None
        if kind == "CURRENCY":
            curr = detect_currency_symbol(m.group(0)) or (default_currency.upper() if default_currency else "NONE")
            scale = q_scale_exp
            if scale_inherited and scale != 0:
                note = f"Scale inherited from document header ({curr} {q_scale_label})"
        seen_keys.add(key)
        params.append(
            PolicyParameter(
                key=key,
                value=str(dec),
                kind=kind,
                currency=curr,
                scale_exp=scale,
                source_quote=m.group(0).strip(),
                scale_note=note,
            )
        )

    return AuditPolicyContext(
        parameters=params,
        document_scale_exp=default_scale_exp,
        document_scale_label=default_scale_label,
    )


_POLICY_JSON_SCHEMA: Dict[str, Any] = {
    "type": "json_schema",
    "json_schema": {
        "name": "audit_policy_context",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "parameters": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "key": {"type": "string"},
                            "value": {"type": "string"},
                            "kind": {"type": "string", "enum": ["CURRENCY", "PERCENT", "DAYS", "COUNT"]},
                            "currency": {"type": "string"},
                            "source_quote": {"type": "string"},
                        },
                        "required": ["key", "value", "kind", "currency", "source_quote"],
                        "additionalProperties": False,
                    },
                }
            },
            "required": ["parameters"],
            "additionalProperties": False,
        },
    },
}


def extract_policy_context(
    question: str,
    doc: Any,
    llm_callable: Optional[Callable[[str, str, Optional[Dict[str, Any]]], Any]] = None,
) -> AuditPolicyContext:
    """
    Stage 0.5 Policy-Context Extractor:
      1. Run deterministic regex extraction on the prompt.
      2. Optionally enrich via constrained LLM extraction (verifying every source_quote exists in prompt).
    """
    scale_exp, scale_label = detect_document_scale(doc)
    default_curr = str(getattr(doc, "currency", "") or "")
    det_ctx = extract_policy_context_deterministic(
        question=question,
        default_currency=default_curr,
        default_scale_exp=scale_exp,
        default_scale_label=scale_label,
    )

    # Only invoke LLM policy extractor if prompt contains numbers that might be external rules
    has_numbers = bool(re.search(r"\d", question or ""))
    if llm_callable is None or not has_numbers:
        return det_ctx

    sys_p = (
        "Extract ONLY explicit user-supplied policy thresholds, margins, limits, or day cutoffs "
        "from QUESTION. Every `source_quote` MUST be an exact substring of QUESTION. "
        "If none exist, return {\"parameters\": []}."
    )
    usr_p = f"QUESTION: {question}\nDOCUMENT_CURRENCY: {default_curr or 'UNKNOWN'}\nDOCUMENT_SCALE: {scale_label}"
    try:
        resp = llm_callable(sys_p, usr_p, _POLICY_JSON_SCHEMA)
        raw = resp.get("content", "") if isinstance(resp, dict) else str(resp or "")
        s_i, e_i = raw.find("{"), raw.rfind("}")
        if s_i == -1 or e_i <= s_i:
            return det_ctx
        parsed = json.loads(raw[s_i : e_i + 1])
        existing_keys = {p.key for p in det_ctx.parameters}
        existing_quotes = {p.source_quote.lower() for p in det_ctx.parameters}
        for item in parsed.get("parameters") or []:
            key = re.sub(r"[^a-z0-9_]", "_", str(item.get("key") or "").lower()).strip("_")
            quote = str(item.get("source_quote") or "").strip()
            if not key or not quote or quote.lower() not in (question or "").lower():
                continue
            if key in existing_keys or quote.lower() in existing_quotes:
                continue
            cleaned, _ = normalize_numeric_string(str(item.get("value") or ""))
            try:
                dec = Decimal(cleaned)
            except InvalidOperation:
                continue
            kind = item.get("kind") if item.get("kind") in {"CURRENCY", "PERCENT", "DAYS", "COUNT"} else "CURRENCY"
            curr = str(item.get("currency") or (default_curr if kind == "CURRENCY" else "NONE")).upper()
            det_ctx.parameters.append(
                PolicyParameter(
                    key=key,
                    value=str(dec),
                    kind=kind,
                    currency=curr if kind == "CURRENCY" else "NONE",
                    scale_exp=scale_exp if kind == "CURRENCY" else 0,
                    source_quote=quote,
                )
            )
            existing_keys.add(key)
    except Exception:  # noqa: BLE001
        pass

    return det_ctx
