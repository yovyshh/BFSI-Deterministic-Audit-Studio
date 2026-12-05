"""
Input Validator: structural completeness, calendar dates, strict Decimal syntax,
and currency consistency. Never modifies raw extracted values.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

from config import ACCEPTED_DATE_FORMATS
from schemas.document import DataQualityStatus, DocumentProfile, ExtractionStatus, FinancialDocument
from schemas.money import parse_decimal_strict


class ValidationIssue(BaseModel):
    severity: str  # ERROR | REVIEW | WARNING
    layer: str  # input | extraction | financial
    code: str
    message: str
    field: Optional[str] = None
    transaction_id: Optional[str] = None
    raw_value: Optional[Any] = None
    evidence: Dict[str, Any] = Field(default_factory=dict)


class ValidationBundle(BaseModel):
    extraction_status: ExtractionStatus = ExtractionStatus.ACCEPTABLE
    data_quality_status: DataQualityStatus = DataQualityStatus.COMPLETE
    issues: List[ValidationIssue] = Field(default_factory=list)

    @property
    def has_errors(self) -> bool:
        return any(i.severity == "ERROR" for i in self.issues)

    @property
    def requires_review(self) -> bool:
        return (
            self.extraction_status != ExtractionStatus.ACCEPTABLE
            or self.data_quality_status != DataQualityStatus.COMPLETE
            or any(i.severity in {"ERROR", "REVIEW"} for i in self.issues)
        )


def is_valid_iso_date(date_str: str) -> bool:
    if not date_str or not isinstance(date_str, str):
        return False
    cleaned = date_str.strip()
    for fmt in ACCEPTED_DATE_FORMATS:
        try:
            datetime.strptime(cleaned, fmt)
            return True
        except ValueError:
            continue
    return False


class InputValidator:
    """Validates mandatory document fields, dates, strict Decimal syntax, and currency."""

    def validate(self, doc: FinancialDocument) -> List[ValidationIssue]:
        issues: List[ValidationIssue] = []

        if not doc.document_id:
            issues.append(
                ValidationIssue(
                    severity="ERROR",
                    layer="input",
                    code="MISSING_DOCUMENT_ID",
                    message="Mandatory field 'document_id' is missing.",
                    field="document_id",
                )
            )
        if not doc.account_reference and doc.document_profile != DocumentProfile.INVOICE_OR_LEDGER:
            issues.append(
                ValidationIssue(
                    severity="REVIEW",
                    layer="input",
                    code="MISSING_ACCOUNT_REFERENCE",
                    message="Field 'account_reference' is missing or empty.",
                    field="account_reference",
                )
            )
        if not doc.currency:
            issues.append(
                ValidationIssue(
                    severity="ERROR",
                    layer="input",
                    code="MISSING_CURRENCY",
                    message="Mandatory field 'currency' is missing.",
                    field="currency",
                )
            )

        # Validate raw statement-level monetary strings
        for field_name in (
            "opening_balance",
            "reported_closing_balance",
            "reported_total_credits",
            "reported_total_debits",
        ):
            if field_name in doc.raw_fields and doc.raw_fields[field_name] is not None:
                raw_val = doc.raw_fields[field_name]
                if not (isinstance(raw_val, str) and raw_val.strip() == ""):
                    try:
                        parse_decimal_strict(raw_val, field_name=field_name)
                    except ValueError as exc:
                        issues.append(
                            ValidationIssue(
                                severity="ERROR",
                                layer="input",
                                code="INVALID_DECIMAL_VALUE",
                                message=str(exc),
                                field=field_name,
                                raw_value=raw_val,
                            )
                        )

        if not doc.transactions:
            issues.append(
                ValidationIssue(
                    severity="REVIEW",
                    layer="input",
                    code="EMPTY_TRANSACTIONS",
                    message="Document contains zero transaction rows.",
                    field="transactions",
                )
            )

        seen_ids: set[str] = set()
        for idx, txn in enumerate(doc.transactions):
            tid = txn.transaction_id or f"ROW_{idx}"
            if not txn.transaction_id:
                issues.append(
                    ValidationIssue(
                        severity="ERROR",
                        layer="input",
                        code="MISSING_TRANSACTION_ID",
                        message=f"Transaction at index {idx} is missing 'transaction_id'.",
                        field="transaction_id",
                        transaction_id=tid,
                        evidence=txn.provenance_dict(),
                    )
                )
            elif txn.transaction_id in seen_ids:
                issues.append(
                    ValidationIssue(
                        severity="REVIEW",
                        layer="input",
                        code="DUPLICATE_SOURCE_TRANSACTION_ID",
                        message=f"Duplicate source transaction_id '{txn.transaction_id}' detected.",
                        field="transaction_id",
                        transaction_id=txn.transaction_id,
                        evidence=txn.provenance_dict(),
                    )
                )
            else:
                seen_ids.add(txn.transaction_id)

            if not is_valid_iso_date(txn.date):
                if doc.document_profile == DocumentProfile.INVOICE_OR_LEDGER and (not txn.date or not txn.date.strip()):
                    pass  # Invoice line items do not require per-row dates
                else:
                    issues.append(
                        ValidationIssue(
                            severity="ERROR",
                            layer="input",
                            code="INVALID_TRANSACTION_DATE",
                            message=f"Transaction '{tid}' has invalid date '{txn.date}' (expected YYYY-MM-DD).",
                            field="date",
                            transaction_id=tid,
                            raw_value=txn.date,
                            evidence=txn.provenance_dict(),
                        )
                    )

            if txn.currency and doc.currency and txn.currency != doc.currency:
                issues.append(
                    ValidationIssue(
                        severity="ERROR",
                        layer="input",
                        code="UNEXPECTED_CURRENCY_CHANGE",
                        message=(
                            f"Transaction '{tid}' currency '{txn.currency}' differs from "
                            f"document currency '{doc.currency}'."
                        ),
                        field="currency",
                        transaction_id=tid,
                        raw_value=txn.currency,
                        evidence=txn.provenance_dict(),
                    )
                )

            for field_name in ("debit", "credit", "running_balance"):
                if field_name in txn.raw_fields and txn.raw_fields[field_name] is not None:
                    raw_val = txn.raw_fields[field_name]
                    if not (isinstance(raw_val, str) and raw_val.strip() == ""):
                        try:
                            parse_decimal_strict(raw_val, field_name=field_name)
                        except ValueError as exc:
                            issues.append(
                                ValidationIssue(
                                    severity="ERROR",
                                    layer="input",
                                    code="INVALID_DECIMAL_VALUE",
                                    message=f"Transaction '{tid}': {exc}",
                                    field=field_name,
                                    transaction_id=tid,
                                    raw_value=raw_val,
                                    evidence=txn.provenance_dict(),
                                )
                            )

        return issues
