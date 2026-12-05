"""
Financial Data Quality Validator.

Evaluates domain-level financial safety rules and computes DataQualityStatus:
  - COMPLETE        : All required monetary fields are present and valid.
  - INCOMPLETE      : Missing balances, missing transaction amounts, or missing
                      running balances where partial data exists.
  - REQUIRES_REVIEW : Contradictory debit/credit, negative amounts, or errors.
"""

from __future__ import annotations

from typing import List, Tuple

from config import ZERO_DECIMAL
from schemas.document import DataQualityStatus, DocumentProfile, ExtractionStatus, FinancialDocument
from .extraction_validator import ExtractionValidator
from .input_validator import InputValidator, ValidationBundle, ValidationIssue


class FinancialValidator:
    """Enforces BFSI banking transaction safety invariants."""

    def validate(self, doc: FinancialDocument) -> Tuple[DataQualityStatus, List[ValidationIssue]]:
        issues: List[ValidationIssue] = []
        has_review = False
        has_incomplete = False

        if doc.document_profile != DocumentProfile.INVOICE_OR_LEDGER:
            if doc.opening_balance is None:
                has_incomplete = True
                issues.append(
                    ValidationIssue(
                        severity="REVIEW",
                        layer="financial",
                        code="MISSING_OPENING_BALANCE",
                        message="Document is missing 'opening_balance'.",
                        field="opening_balance",
                    )
                )
            if doc.reported_closing_balance is None:
                has_incomplete = True
                issues.append(
                    ValidationIssue(
                        severity="REVIEW",
                        layer="financial",
                        code="MISSING_CLOSING_BALANCE",
                        message="Document is missing 'reported_closing_balance'.",
                        field="reported_closing_balance",
                    )
                )

        rb_present = sum(1 for t in doc.transactions if t.running_balance is not None)
        if 0 < rb_present < len(doc.transactions):
            has_incomplete = True
            issues.append(
                ValidationIssue(
                    severity="WARNING",
                    layer="financial",
                    code="PARTIAL_RUNNING_BALANCES",
                    message=(
                        f"Only {rb_present} of {len(doc.transactions)} transactions have a reported running_balance."
                    ),
                    field="running_balance",
                )
            )

        for txn in doc.transactions:
            tid = txn.transaction_id or "UNKNOWN"

            if txn.debit is None and txn.credit is None:
                has_incomplete = True
                issues.append(
                    ValidationIssue(
                        severity="REVIEW",
                        layer="financial",
                        code="MISSING_TRANSACTION_AMOUNT",
                        message=f"Transaction '{tid}' is missing both debit and credit values.",
                        field="debit/credit",
                        transaction_id=tid,
                        evidence=txn.provenance_dict(),
                    )
                )
                continue

            if txn.debit is not None and txn.debit < ZERO_DECIMAL:
                has_review = True
                issues.append(
                    ValidationIssue(
                        severity="ERROR",
                        layer="financial",
                        code="NEGATIVE_DEBIT_AMOUNT",
                        message=f"Transaction '{tid}' has negative debit ({txn.debit}).",
                        field="debit",
                        transaction_id=tid,
                        raw_value=str(txn.debit),
                        evidence=txn.provenance_dict(),
                    )
                )

            if txn.credit is not None and txn.credit < ZERO_DECIMAL:
                has_review = True
                issues.append(
                    ValidationIssue(
                        severity="ERROR",
                        layer="financial",
                        code="NEGATIVE_CREDIT_AMOUNT",
                        message=f"Transaction '{tid}' has negative credit ({txn.credit}).",
                        field="credit",
                        transaction_id=tid,
                        raw_value=str(txn.credit),
                        evidence=txn.provenance_dict(),
                    )
                )

            dr = txn.debit if txn.debit is not None else ZERO_DECIMAL
            cr = txn.credit if txn.credit is not None else ZERO_DECIMAL
            if dr > ZERO_DECIMAL and cr > ZERO_DECIMAL and not txn.allow_both_debit_and_credit:
                has_review = True
                issues.append(
                    ValidationIssue(
                        severity="ERROR",
                        layer="financial",
                        code="CONTRADICTORY_DEBIT_AND_CREDIT",
                        message=(
                            f"Transaction '{tid}' has both positive debit ({dr}) and positive credit ({cr})."
                        ),
                        field="debit/credit",
                        transaction_id=tid,
                        evidence=txn.provenance_dict(),
                    )
                )

            if dr == ZERO_DECIMAL and cr == ZERO_DECIMAL:
                issues.append(
                    ValidationIssue(
                        severity="WARNING",
                        layer="financial",
                        code="ZERO_VALUE_TRANSACTION",
                        message=f"Transaction '{tid}' has zero debit and zero credit.",
                        field="debit/credit",
                        transaction_id=tid,
                        evidence=txn.provenance_dict(),
                    )
                )

        if has_review:
            status = DataQualityStatus.REQUIRES_REVIEW
        elif has_incomplete:
            status = DataQualityStatus.INCOMPLETE
        else:
            status = DataQualityStatus.COMPLETE

        return status, issues

    @classmethod
    def run_all_validations(
        cls,
        doc: FinancialDocument,
        min_confidence: float = 0.85,
    ) -> ValidationBundle:
        """Run InputValidator, ExtractionValidator, and FinancialValidator together."""
        in_issues = InputValidator().validate(doc)
        ext_status, ext_issues = ExtractionValidator(min_confidence=min_confidence).validate(doc)
        fin_status, fin_issues = cls().validate(doc)

        all_issues = in_issues + ext_issues + fin_issues

        # Escalate statuses if blocking input errors were detected
        if any(i.severity == "ERROR" for i in in_issues):
            if ext_status == ExtractionStatus.ACCEPTABLE and any(
                i.code == "INVALID_DECIMAL_VALUE" for i in in_issues
            ):
                ext_status = ExtractionStatus.INVALID
            fin_status = DataQualityStatus.REQUIRES_REVIEW
        elif ext_status != ExtractionStatus.ACCEPTABLE and fin_status == DataQualityStatus.COMPLETE:
            fin_status = DataQualityStatus.REQUIRES_REVIEW

        return ValidationBundle(
            extraction_status=ext_status,
            data_quality_status=fin_status,
            issues=all_issues,
        )
