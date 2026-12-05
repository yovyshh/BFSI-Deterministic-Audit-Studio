"""
Tests for Phase 1: Canonical Pydantic schemas, strict Decimal safety,
and 3-layer validation (Input, Extraction, Financial).
Covers Scenarios 6, 7, 8, 9.
"""

from decimal import Decimal
import json
import pytest

from config import SAMPLES_DIR
from computation.arithmetic_engine import ArithmeticEngine
from schemas.document import DataQualityStatus, ExtractionStatus, FinancialDocument
from schemas.money import format_money, parse_decimal_strict
from validation.financial_validator import FinancialValidator


def _load(name: str) -> dict:
    with (SAMPLES_DIR / name).open("r", encoding="utf-8") as fh:
        return json.load(fh)


def test_decimal_precision_and_float_rejection():
    assert ArithmeticEngine.add([Decimal("0.10"), Decimal("0.20")]) == Decimal("0.30")
    with pytest.raises(ValueError, match="never float"):
        parse_decimal_strict(100.50, field_name="credit")
    assert format_money(Decimal("1234.5"), "INR") == "1234.50"
    assert format_money(Decimal("1234.5"), "JPY") == "1235"


def test_scenario_6_invalid_financial_values():
    doc = FinancialDocument.from_raw_dict(_load("invalid_statement.json"))
    bundle = FinancialValidator.run_all_validations(doc)
    codes = {i.code for i in bundle.issues}
    assert "INVALID_TRANSACTION_DATE" in codes
    assert "NEGATIVE_DEBIT_AMOUNT" in codes
    assert "CONTRADICTORY_DEBIT_AND_CREDIT" in codes
    assert bundle.data_quality_status == DataQualityStatus.REQUIRES_REVIEW


def test_scenario_7_incomplete_extraction():
    doc = FinancialDocument.from_raw_dict(_load("incomplete_statement.json"))
    bundle = FinancialValidator.run_all_validations(doc)
    codes = {i.code for i in bundle.issues}
    assert "MISSING_OPENING_BALANCE" in codes
    assert "MISSING_TRANSACTION_AMOUNT" in codes
    assert bundle.data_quality_status == DataQualityStatus.INCOMPLETE


def test_scenario_8_ambiguous_ocr_distinguished_from_math():
    """Mathematically balanced statement with low OCR confidence must be AMBIGUOUS + REQUIRES_REVIEW."""
    doc = FinancialDocument.from_raw_dict(_load("ambiguous_ocr_statement.json"))
    bundle = FinancialValidator.run_all_validations(doc)
    assert bundle.extraction_status == ExtractionStatus.AMBIGUOUS
    assert bundle.data_quality_status == DataQualityStatus.REQUIRES_REVIEW
    codes = {i.code for i in bundle.issues}
    assert "LOW_EXTRACTION_CONFIDENCE" in codes
    assert "AMBIGUOUS_EXTRACTED_TEXT" in codes


def test_scenario_9_multi_currency_and_unexpected_currency_change():
    raw = _load("usd_statement.json")
    doc_usd = FinancialDocument.from_raw_dict(raw)
    bundle_ok = FinancialValidator.run_all_validations(doc_usd)
    assert bundle_ok.extraction_status == ExtractionStatus.ACCEPTABLE
    assert bundle_ok.data_quality_status == DataQualityStatus.COMPLETE

    # Inject unexpected INR transaction inside USD statement
    raw["transactions"][0]["currency"] = "INR"
    doc_mixed = FinancialDocument.from_raw_dict(raw)
    bundle_bad = FinancialValidator.run_all_validations(doc_mixed)
    codes = {i.code for i in bundle_bad.issues}
    assert "UNEXPECTED_CURRENCY_CHANGE" in codes
    assert bundle_bad.data_quality_status == DataQualityStatus.REQUIRES_REVIEW
