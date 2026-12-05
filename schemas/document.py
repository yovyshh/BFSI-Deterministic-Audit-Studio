"""
Canonical FinancialDocument schema and status enumerations.

Maintains strict separation between three orthogonal concepts:
  1. ExtractionStatus : ACCEPTABLE | AMBIGUOUS | INVALID
  2. DataQualityStatus: COMPLETE | INCOMPLETE | REQUIRES_REVIEW
  3. AuditStatus      : PASS | FAIL | REVIEW | NOT_RUN
"""

from __future__ import annotations

from decimal import Decimal
from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, ConfigDict, Field, field_serializer

from .money import format_money, parse_decimal_strict
from .transaction import TransactionRecord


class ExtractionStatus(str, Enum):
    ACCEPTABLE = "ACCEPTABLE"
    AMBIGUOUS = "AMBIGUOUS"
    INVALID = "INVALID"


class DataQualityStatus(str, Enum):
    COMPLETE = "COMPLETE"
    INCOMPLETE = "INCOMPLETE"
    REQUIRES_REVIEW = "REQUIRES_REVIEW"


class AuditStatus(str, Enum):
    PASS = "PASS"
    FAIL = "FAIL"
    REVIEW = "REVIEW"
    NOT_RUN = "NOT_RUN"
    NOT_APPLICABLE = "NOT_APPLICABLE"


class ProcessingStatus(str, Enum):
    INGESTED = "INGESTED"
    PROCESSED = "PROCESSED"
    INVALIDATED = "INVALIDATED"
    FAILED = "FAILED"
    NEEDS_HUMAN_REVIEW = "NEEDS_HUMAN_REVIEW"
    AWAITING_HUMAN_REVIEW = "AWAITING_HUMAN_REVIEW"


class DocumentProfile(str, Enum):
    BANK_STATEMENT = "BANK_STATEMENT"
    INCOME_EXPENDITURE = "INCOME_EXPENDITURE"
    RECEIPTS_PAYMENTS = "RECEIPTS_PAYMENTS"
    TRIAL_BALANCE = "TRIAL_BALANCE"
    INVOICE_OR_LEDGER = "INVOICE_OR_LEDGER"


class FinancialDocument(BaseModel):
    """Canonical representation of an ingested financial statement/document."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    document_id: str
    statement_id: str
    version: int = 1
    document_type: str = "bank_statement"
    document_profile: DocumentProfile = DocumentProfile.BANK_STATEMENT
    account_reference: str = ""
    currency: str = ""
    statement_period: Optional[str] = None
    opening_balance: Optional[Decimal] = None
    reported_closing_balance: Optional[Decimal] = None
    reported_total_credits: Optional[Decimal] = None
    reported_total_debits: Optional[Decimal] = None
    reported_subtotal: Optional[Decimal] = None
    tax_rate_pct: Optional[Decimal] = None
    reported_tax_total: Optional[Decimal] = None
    reported_grand_total: Optional[Decimal] = None
    reported_net_movement: Optional[Decimal] = None
    reported_transaction_count: Optional[int] = None
    expected_references: Optional[List[str]] = None
    transactions: List[TransactionRecord] = Field(default_factory=list)
    extraction_method: str = "structured_json"
    extractor_version: str = "1.0.0"
    rule_engine_version: str = "1.0.0"
    extraction_status: ExtractionStatus = ExtractionStatus.ACCEPTABLE
    data_quality_status: DataQualityStatus = DataQualityStatus.COMPLETE
    processing_status: ProcessingStatus = ProcessingStatus.INGESTED
    source_filename: Optional[str] = None
    content_hash: Optional[str] = None
    doc_sha256: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)
    raw_fields: Dict[str, Any] = Field(default_factory=dict)

    @field_serializer(
        "opening_balance",
        "reported_closing_balance",
        "reported_total_credits",
        "reported_total_debits",
        "reported_subtotal",
        "tax_rate_pct",
        "reported_tax_total",
        "reported_grand_total",
        "reported_net_movement",
    )
    def _serialize_money(self, value: Optional[Decimal]) -> Optional[str]:
        return format_money(value, currency=self.currency)

    @classmethod
    def from_raw_dict(
        cls,
        data: Dict[str, Any],
        document_id: Optional[str] = None,
        extraction_method: str = "structured_json",
        source_filename: Optional[str] = None,
        content_hash: Optional[str] = None,
    ) -> "FinancialDocument":
        raw_fields = dict(data)
        stmt_id = str(data.get("statement_id") or data.get("document_id") or "").strip()
        doc_id = str(document_id or data.get("document_id") or stmt_id).strip()
        currency = str(data.get("currency", "")).strip().upper()
        method = str(data.get("extraction_method") or extraction_method).strip()

        def _try_dec(key: str) -> Optional[Decimal]:
            val = data.get(key)
            if val is None or (isinstance(val, str) and val.strip() == ""):
                return None
            try:
                return parse_decimal_strict(val, field_name=key)
            except ValueError:
                return None

        txns: List[TransactionRecord] = []
        raw_txns = data.get("transactions")
        if isinstance(raw_txns, list):
            for item in raw_txns:
                if isinstance(item, dict):
                    txns.append(
                        TransactionRecord.from_raw_dict(
                            item,
                            document_id=doc_id,
                            default_currency=currency or None,
                            default_method=method,
                        )
                    )

        rep_cnt = data.get("reported_transaction_count")
        if not (isinstance(rep_cnt, int) and not isinstance(rep_cnt, bool)):
            rep_cnt = None

        exp_refs = data.get("expected_references")
        if isinstance(exp_refs, list):
            exp_refs = [str(x).strip() for x in exp_refs if str(x).strip()]
        else:
            exp_refs = None

        from .normalizer import classify_document_profile

        doc_type = str(data.get("document_type") or data.get("source_type") or "bank_statement").strip()
        op_bal = _try_dec("opening_balance")
        cl_bal = _try_dec("reported_closing_balance")
        prof_raw = data.get("document_profile")
        if prof_raw and str(prof_raw).upper() in DocumentProfile.__members__:
            doc_profile = DocumentProfile(str(prof_raw).upper())
        else:
            doc_profile = DocumentProfile(
                classify_document_profile(
                    raw_doc_type=doc_type,
                    has_opening_closing=(op_bal is not None or cl_bal is not None),
                    sections=[t.section for t in txns],
                )
            )

        return cls(
            document_id=doc_id,
            statement_id=stmt_id or doc_id,
            version=int(data.get("version", 1)),
            document_type=doc_type,
            document_profile=doc_profile,
            account_reference=str(data.get("account_reference", "")).strip(),
            currency=currency,
            statement_period=data.get("statement_period"),
            opening_balance=op_bal,
            reported_closing_balance=cl_bal,
            reported_total_credits=_try_dec("reported_total_credits"),
            reported_total_debits=_try_dec("reported_total_debits"),
            reported_subtotal=_try_dec("reported_subtotal"),
            tax_rate_pct=_try_dec("tax_rate_pct"),
            reported_tax_total=_try_dec("reported_tax_total"),
            reported_grand_total=_try_dec("reported_grand_total"),
            reported_net_movement=_try_dec("reported_net_movement"),
            reported_transaction_count=rep_cnt,
            expected_references=exp_refs,
            transactions=txns,
            extraction_method=method,
            extractor_version=str(data.get("extractor_version") or "1.0.0"),
            rule_engine_version=str(data.get("rule_engine_version") or "1.0.0"),
            source_filename=source_filename or data.get("source_filename"),
            content_hash=content_hash or data.get("content_hash"),
            doc_sha256=data.get("doc_sha256") or content_hash or data.get("content_hash"),
            metadata=dict(data.get("metadata") or {}),
            raw_fields=raw_fields,
        )
