"""
Pure-Python Deterministic Currency, Account-Code & OCR Normalization Utility.

All monetary parsing uses `decimal.Decimal` (never `float`).
Handles:
  - Indian (8,97,79,010.00) and Western (89,779,010.00) comma grouping
  - Currency symbols (₹, INR, $, USD, €, EUR, £, GBP)
  - DR/CR suffixes and parenthesized negatives (4,500.00)
  - OCR space-separated decimal repairs ("90,000 00" -> Decimal("90000.00"))
    recording SPACE_DECIMAL_REPAIRED while preserving raw_amount_text
  - Separating embedded treasury/ledger head codes (130/131, 210-212, 290/297)
  - Subtotal / carried-forward row detection
  - Never silently coerces unparseable non-blank text into 0.00
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from typing import Any, List, Optional, Tuple

_SPACE_DECIMAL_RE = re.compile(r"(\d)\s+(\d{2})$")
_CURRENCY_RE = re.compile(r"(?:rs\.?|inr|usd|eur|gbp|aed|sgd|jpy|[₹$€£])", flags=re.IGNORECASE)
_HEAD_CODE_RE = re.compile(r"(?:\s+|/|(?<=[A-Za-z]))(\d{2,4})([/\-])(\d{2,4}(?:[/\-]\d{2,4})?)\s*$")
_SUBTOTAL_RE = re.compile(
    r"^(?:sub[\s\-]*total|total\b|grand\s+total|carried\s+forward|brought\s+forward|c/f|b/f)\b",
    flags=re.IGNORECASE,
)
_BLANK_TOKENS = {"", "-", "—", "–", "--", "null", "none", "n/a", "na", "nil"}
_THOUSANDS_DOT_ONLY_RE = re.compile(r"^[+-]?\d{1,3}(?:\.\d{3})+$")


def normalize_numeric_string(raw: str) -> Tuple[str, List[str]]:
    """
    Normalize currency symbols, spaces, Indian/US grouping, European (1.234.567,89)
    formatting, and OCR space-separated decimals into a standard '.'-decimal string.
    Returns (cleaned_str, warnings).
    """
    warnings: List[str] = []
    work = _CURRENCY_RE.sub("", (raw or "").strip()).strip()
    work = re.sub(r"\s*(?:DR|CR)\s*$", "", work, flags=re.IGNORECASE).strip()

    if _SPACE_DECIMAL_RE.search(work) and not re.search(r"[.,]\d{1,2}$", work):
        prefix = work[:-2].rstrip()
        dec2 = work[-2:]
        prefix = prefix.replace(",", "").replace(".", "").replace(" ", "")
        if prefix and prefix.lstrip("+-").isdigit():
            work = f"{prefix}.{dec2}"
            warnings.append("SPACE_DECIMAL_REPAIRED")
            return work, warnings

    work = work.replace(" ", "")
    if "," in work and "." in work:
        if work.rfind(",") > work.rfind("."):
            # European format: 5.270.934,81 -> 5270934.81
            work = work.replace(".", "").replace(",", ".")
        else:
            # US / Indian format: 8,54,20,000.00 -> 85420000.00
            work = work.replace(",", "")
    elif "," in work:
        if work.count(",") == 1 and re.match(r"^[+-]?\d+,\d{1,2}$", work):
            work = work.replace(",", ".")
        else:
            work = work.replace(",", "")
    elif work.count(".") > 1 and _THOUSANDS_DOT_ONLY_RE.match(work):
        work = work.replace(".", "")

    return work, warnings


@dataclass
class NormalizedAmount:
    value: Optional[Decimal]
    raw_text: str
    is_blank: bool
    warnings: List[str] = field(default_factory=list)
    detected_currency: Optional[str] = None
    unparseable: bool = False


def detect_currency_symbol(text: str) -> Optional[str]:
    low = (text or "").lower()
    if "₹" in low or "inr" in low or "rs." in low:
        return "INR"
    if "$" in low or "usd" in low:
        return "USD"
    if "€" in low or "eur" in low:
        return "EUR"
    if "£" in low or "gbp" in low:
        return "GBP"
    return None


def normalize_amount(raw: Any) -> NormalizedAmount:
    """Parse any raw monetary cell deterministically into Decimal without silent 0.00 coercion."""
    if raw is None:
        return NormalizedAmount(value=None, raw_text="", is_blank=True)

    raw_text = str(raw)
    stripped = raw_text.strip()
    if stripped == "" or stripped.lower() in {"null", "none"}:
        return NormalizedAmount(value=None, raw_text=raw_text, is_blank=True)

    if stripped in {"-", "—", "–", "--"}:
        return NormalizedAmount(value=None, raw_text=raw_text, is_blank=True)

    warnings: List[str] = []
    detected_curr = detect_currency_symbol(stripped)

    work = stripped
    is_negative = False
    if work.startswith("(") and work.endswith(")"):
        is_negative = True
        work = work[1:-1].strip()

    work, warnings = normalize_numeric_string(work)
    if not work or work.lower() in _BLANK_TOKENS:
        return NormalizedAmount(value=None, raw_text=raw_text, is_blank=True, warnings=warnings)

    try:
        dec = Decimal(work)
        if is_negative:
            dec = -abs(dec)
        return NormalizedAmount(
            value=dec,
            raw_text=raw_text,
            is_blank=False,
            warnings=warnings,
            detected_currency=detected_curr,
            unparseable=False,
        )
    except InvalidOperation:
        warnings.append("UNPARSEABLE_AMOUNT")
        return NormalizedAmount(
            value=None,
            raw_text=raw_text,
            is_blank=False,
            warnings=warnings,
            detected_currency=detected_curr,
            unparseable=True,
        )


def extract_account_code(description: str) -> Tuple[str, Optional[str], Optional[str]]:
    """
    Separate trailing treasury/ledger head codes (e.g. 130/131, 130-139, 290/297, 210-212)
    from description and return (clean_description, account_code, account_code_prefix).
    """
    text = (description or "").strip()
    m = _HEAD_CODE_RE.search(text)
    if not m:
        return text, None, None
    prefix = m.group(1).strip()
    code = f"{prefix}{m.group(2)}{m.group(3).strip()}"
    clean_desc = text[: m.start()].rstrip(" /-")
    return clean_desc or text, code, prefix


def is_subtotal_description(description: str) -> bool:
    """Return True if a row description represents a subtotal/total/carried-forward line."""
    return bool(_SUBTOTAL_RE.match((description or "").strip()))


def classify_document_profile(
    raw_doc_type: str = "",
    has_opening_closing: bool = False,
    sections: Optional[List[str]] = None,
    text_hint: str = "",
) -> str:
    """Classify document into one of the 5 canonical DocumentProfile values."""
    dt = (raw_doc_type or "").strip().upper()
    hint = (text_hint or "").lower()
    sec_set = {s.upper() for s in (sections or [])}

    if dt in {"INCOME_EXPENDITURE", "INCOME_EXPENDITURE_STATEMENT"} or (
        {"INCOME", "EXPENDITURE"} & sec_set and not has_opening_closing
    ) or ("income & expenditure" in hint or "income and expenditure" in hint):
        return "INCOME_EXPENDITURE"
    if dt in {"RECEIPTS_PAYMENTS", "RECEIPTS_AND_PAYMENTS"} or (
        {"RECEIPT", "PAYMENT"} & sec_set
    ) or ("receipts & payments" in hint or "receipts and payments" in hint):
        return "RECEIPTS_PAYMENTS"
    if dt == "TRIAL_BALANCE" or "trial balance" in hint:
        return "TRIAL_BALANCE"
    if dt in {"INVOICE_OR_LEDGER", "INVOICE"} or "invoice" in hint:
        return "INVOICE_OR_LEDGER"
    return "BANK_STATEMENT"
