"""
Extraction Quality Validator.

Evaluates ExtractionStatus independently of financial correctness:
  - ACCEPTABLE : All extraction indicators meet quality thresholds.
  - AMBIGUOUS  : Low OCR confidence, ambiguous tokens (e.g., [ILLEGIBLE]),
                 or missing provenance on OCR-extracted rows.
  - INVALID    : Unparseable/corrupted extraction payload.

NOTE: High OCR confidence does NOT guarantee financial correctness; deterministic
reconciliation and audit rules still run independently.
"""

from __future__ import annotations

from typing import List, Tuple

from config import DEFAULT_MIN_EXTRACTION_CONFIDENCE
from schemas.document import ExtractionStatus, FinancialDocument
from .input_validator import ValidationIssue

AMBIGUOUS_MARKERS = ("[missing]", "[illegible]", "???", "n/a", "unclear")


class ExtractionValidator:
    """Assesses upstream extraction reliability without altering extracted data."""

    def __init__(self, min_confidence: float = DEFAULT_MIN_EXTRACTION_CONFIDENCE) -> None:
        self.min_confidence = min_confidence

    def validate(self, doc: FinancialDocument) -> Tuple[ExtractionStatus, List[ValidationIssue]]:
        issues: List[ValidationIssue] = []
        has_invalid = False
        has_ambiguous = False

        if not doc.transactions and doc.opening_balance is None and doc.reported_closing_balance is None:
            has_invalid = True
            issues.append(
                ValidationIssue(
                    severity="ERROR",
                    layer="extraction",
                    code="EMPTY_EXTRACTION_PAYLOAD",
                    message="Extraction produced neither balances nor transactions.",
                )
            )

        for txn in doc.transactions:
            tid = txn.transaction_id or "UNKNOWN"

            # Confidence checks
            if txn.extraction_confidence is not None:
                if not (0.0 <= txn.extraction_confidence <= 1.0):
                    has_invalid = True
                    issues.append(
                        ValidationIssue(
                            severity="ERROR",
                            layer="extraction",
                            code="OUT_OF_RANGE_CONFIDENCE",
                            message=f"Transaction '{tid}' has invalid extraction_confidence={txn.extraction_confidence}.",
                            field="extraction_confidence",
                            transaction_id=tid,
                            raw_value=txn.extraction_confidence,
                            evidence=txn.provenance_dict(),
                        )
                    )
                elif txn.extraction_confidence < self.min_confidence:
                    has_ambiguous = True
                    issues.append(
                        ValidationIssue(
                            severity="REVIEW",
                            layer="extraction",
                            code="LOW_EXTRACTION_CONFIDENCE",
                            message=(
                                f"Transaction '{tid}' extraction confidence {txn.extraction_confidence:.2f} "
                                f"is below threshold {self.min_confidence:.2f}."
                            ),
                            field="extraction_confidence",
                            transaction_id=tid,
                            raw_value=txn.extraction_confidence,
                            evidence=txn.provenance_dict(),
                        )
                    )

            # Unparseable non-blank raw_amount_text (never silently coerce to 0.00)
            if "UNPARSEABLE_AMOUNT" in (txn.normalization_warnings or []):
                has_invalid = True
                issues.append(
                    ValidationIssue(
                        severity="ERROR",
                        layer="extraction",
                        code="UNPARSEABLE_AMOUNT",
                        message=f"Transaction '{tid}' has unparseable non-blank amount '{txn.raw_amount_text}'.",
                        field="amount",
                        transaction_id=tid,
                        raw_value=txn.raw_amount_text,
                        evidence=txn.provenance_dict(),
                    )
                )

            # Ambiguous OCR markers in raw text or description
            raw_txt = (txn.raw_extracted_text or "").lower()
            desc_txt = (txn.description or "").lower()
            if any(m in raw_txt or m in desc_txt for m in AMBIGUOUS_MARKERS):
                has_ambiguous = True
                issues.append(
                    ValidationIssue(
                        severity="REVIEW",
                        layer="extraction",
                        code="AMBIGUOUS_EXTRACTED_TEXT",
                        message=f"Transaction '{tid}' contains ambiguous OCR/extraction markers.",
                        field="raw_extracted_text",
                        transaction_id=tid,
                        raw_value=txn.raw_extracted_text or txn.description,
                        evidence=txn.provenance_dict(),
                    )
                )

        # Conflicting currency symbols across rows without FX data
        row_currencies = {
            c for c in (t.currency for t in doc.transactions) if c and doc.currency and c != doc.currency
        }
        if row_currencies:
            has_ambiguous = True
            issues.append(
                ValidationIssue(
                    severity="REVIEW",
                    layer="extraction",
                    code="CONFLICTING_CURRENCY_SYMBOLS",
                    message=f"Conflicting currencies {sorted(row_currencies)} vs document currency '{doc.currency}'.",
                    field="currency",
                )
            )

        if has_invalid:
            status = ExtractionStatus.INVALID
        elif has_ambiguous:
            status = ExtractionStatus.AMBIGUOUS
        else:
            status = ExtractionStatus.ACCEPTABLE

        return status, issues
