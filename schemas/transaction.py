"""Canonical Pydantic Transaction schema with strict Decimal serialization."""

from __future__ import annotations

from decimal import Decimal
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, ConfigDict, Field, field_serializer

from .money import format_money, parse_decimal_strict
from .normalizer import extract_account_code, is_subtotal_description, normalize_amount


class TransactionRecord(BaseModel):
    """Canonical representation of one normalized financial transaction or statement line item."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    transaction_id: str
    row_uid: str = ""
    sl_no: Optional[str] = None
    section: str = "OTHER"
    document_id: str = ""
    date: str = ""
    description: str = ""
    account_code: Optional[str] = None
    account_code_prefix: Optional[str] = None
    reference: Optional[str] = None
    debit: Optional[Decimal] = None
    credit: Optional[Decimal] = None
    amount: Optional[Decimal] = None
    quantity: Optional[Decimal] = None
    unit_rate: Optional[Decimal] = None
    running_balance: Optional[Decimal] = None
    raw_amount_text: Optional[str] = None
    is_blank_amount: bool = False
    is_subtotal_row: bool = False
    normalization_warnings: List[str] = Field(default_factory=list)
    currency: Optional[str] = None
    source_page: Optional[int] = None
    source_bbox: Optional[List[float]] = None
    raw_extracted_text: Optional[str] = None
    extraction_method: str = "structured_json"
    extraction_confidence: Optional[float] = None
    allow_both_debit_and_credit: bool = False
    raw_fields: Dict[str, Any] = Field(default_factory=dict)

    @field_serializer("debit", "credit", "amount", "quantity", "unit_rate", "running_balance")
    def _serialize_money(self, value: Optional[Decimal]) -> Optional[str]:
        return format_money(value, currency=self.currency)

    @classmethod
    def from_raw_dict(
        cls,
        data: Dict[str, Any],
        document_id: str = "",
        default_currency: Optional[str] = None,
        default_method: str = "structured_json",
    ) -> "TransactionRecord":
        """
        Parse raw dict into TransactionRecord without mutating original values.
        Invalid decimal strings remain recorded in raw_fields for validators to catch.
        """
        raw_fields = dict(data)
        nested_raw = data.get("raw_fields") if isinstance(data.get("raw_fields"), dict) else {}

        def _try_dec(key: str) -> Optional[Decimal]:
            val = data.get(key)
            if val is None or (isinstance(val, str) and val.strip() == ""):
                return None
            try:
                return parse_decimal_strict(val, field_name=key)
            except ValueError:
                return None

        conf_raw = data.get("extraction_confidence")
        conf: Optional[float] = None
        if conf_raw is not None and not isinstance(conf_raw, bool):
            try:
                conf = float(conf_raw)
            except (TypeError, ValueError):
                conf = None

        page_raw = data.get("source_page")
        source_page = page_raw if isinstance(page_raw, int) and not isinstance(page_raw, bool) else None

        bbox_raw = data.get("source_bbox")
        source_bbox: Optional[List[float]] = None
        if isinstance(bbox_raw, list) and len(bbox_raw) == 4:
            try:
                source_bbox = [float(x) for x in bbox_raw]
            except (TypeError, ValueError):
                source_bbox = None

        ref_raw = data.get("reference")
        ref_clean = str(ref_raw).strip() if ref_raw is not None and str(ref_raw).strip() != "" else None

        curr_raw = data.get("currency")
        currency = str(curr_raw).strip().upper() if curr_raw else default_currency

        txn_id = str(data.get("transaction_id", "")).strip()
        row_uid = str(data.get("row_uid") or txn_id).strip()
        sl_raw = data.get("sl_no") if data.get("sl_no") is not None else nested_raw.get("sl_no")
        sl_no = str(sl_raw).strip() if sl_raw is not None and str(sl_raw).strip() != "" else None

        dr_val = _try_dec("debit")
        cr_val = _try_dec("credit")
        amt_val = _try_dec("amount")
        qty_val = _try_dec("quantity") if _try_dec("quantity") is not None else _try_dec("qty")
        rate_val = _try_dec("unit_rate") if _try_dec("unit_rate") is not None else _try_dec("price")
        warnings: List[str] = list(data.get("normalization_warnings") or [])

        raw_amt_text = data.get("raw_amount_text") or nested_raw.get("raw_amount_text")
        if raw_amt_text is not None and str(raw_amt_text).strip() != "":
            norm_res = normalize_amount(raw_amt_text)
            for w in norm_res.warnings:
                if w not in warnings:
                    warnings.append(w)

        is_blank = bool(data.get("is_blank_amount", False) or nested_raw.get("is_blank_null", False))
        if dr_val is None and cr_val is None and amt_val is None:
            is_blank = True

        if is_blank:
            amt_val = None
        elif amt_val is None:
            if cr_val is not None and cr_val > Decimal("0"):
                amt_val = cr_val
            elif dr_val is not None and dr_val > Decimal("0"):
                amt_val = dr_val
            elif cr_val == Decimal("0") and (dr_val is None or dr_val == Decimal("0")) and not is_blank:
                amt_val = Decimal("0.00")

        raw_desc = str(data.get("description", "")).strip()
        acct_code = data.get("account_code") or data.get("hsn_sac") or nested_raw.get("hsn_sac")
        acct_prefix = data.get("account_code_prefix")
        clean_desc = raw_desc
        if not acct_code and raw_desc:
            clean_desc, acct_code, acct_prefix = extract_account_code(raw_desc)
        elif acct_code and not acct_prefix:
            code_s = str(acct_code).strip()
            if "/" in code_s or "-" in code_s:
                m_pref = code_s.split("/")[0].split("-")[0]
                acct_prefix = m_pref if m_pref.isdigit() else None
            elif code_s.isdigit() and len(code_s) >= 4:
                # HSN/SAC code (e.g. 8471 -> '84', 8504 -> '85', 9987 -> '99')
                acct_prefix = code_s[:2]
            elif code_s.isdigit():
                acct_prefix = code_s

        sec_raw = data.get("section") or nested_raw.get("side")
        if sec_raw:
            section = str(sec_raw).strip().upper()
        elif cr_val is not None and cr_val > Decimal("0") and (dr_val is None or dr_val == Decimal("0")):
            section = "CREDIT"
        elif dr_val is not None and dr_val > Decimal("0") and (cr_val is None or cr_val == Decimal("0")):
            section = "DEBIT"
        else:
            section = "OTHER"

        is_sub = bool(data.get("is_subtotal_row", False)) or is_subtotal_description(clean_desc)

        return cls(
            transaction_id=txn_id or row_uid,
            row_uid=row_uid or txn_id,
            sl_no=sl_no,
            section=section,
            document_id=str(data.get("document_id") or document_id).strip(),
            date=str(data.get("date", "")).strip(),
            description=clean_desc,
            account_code=str(acct_code).strip() if acct_code else None,
            account_code_prefix=str(acct_prefix).strip() if acct_prefix else None,
            reference=ref_clean,
            debit=dr_val,
            credit=cr_val,
            amount=amt_val,
            quantity=qty_val,
            unit_rate=rate_val,
            running_balance=_try_dec("running_balance"),
            raw_amount_text=str(raw_amt_text) if raw_amt_text is not None else None,
            is_blank_amount=is_blank,
            is_subtotal_row=is_sub,
            normalization_warnings=warnings,
            currency=currency,
            source_page=source_page,
            source_bbox=source_bbox,
            raw_extracted_text=data.get("raw_extracted_text"),
            extraction_method=str(data.get("extraction_method") or default_method).strip(),
            extraction_confidence=conf,
            allow_both_debit_and_credit=bool(data.get("allow_both_debit_and_credit", False)),
            raw_fields=raw_fields,
        )

    def provenance_dict(self) -> Dict[str, Any]:
        return {
            "document_id": self.document_id,
            "transaction_id": self.transaction_id,
            "date": self.date,
            "reference": self.reference,
            "source_page": self.source_page,
            "source_bbox": self.source_bbox,
            "raw_extracted_text": self.raw_extracted_text,
            "extraction_method": self.extraction_method,
            "extraction_confidence": self.extraction_confidence,
        }
