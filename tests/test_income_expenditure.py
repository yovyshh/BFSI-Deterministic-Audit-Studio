"""Tests for Income & Expenditure T-account parsing, OCR decimal-space trap, and all 5 auditor checks."""

from __future__ import annotations

import json
from pathlib import Path

from domain_audit.income_expenditure import analyze_income_expenditure
from ingestion.document_ingestion import DocumentIngestionService
from integrations.llama_server_client import _clean_money_str, _parse_structured_vision_json
from pipeline.runner import BFSIAuditPipeline
from storage.database import DatabaseManager

KAKINADA_RAW_JSON = json.dumps({
    "document_type": "income_expenditure_statement",
    "institution_name": "Government Polytechnic for Women, Kakinada",
    "currency": "INR",
    "statement_period": "2022-23",
    "default_date": "2023-03-31",
    "printed_income_total": "9,30,57,760.00",
    "printed_expenditure_total": "9,21,48,805.00",
    "income_items": [
        {"sl_no": 1, "description": "Regular staff salary", "amount": "8,97,79,010.00"},
        {"sl_no": 2, "description": "Other fee/amount collected from students", "amount": "22,23,250.00"},
        {"sl_no": 3, "description": "Grant from Government/Private agencies", "amount": "00.00"},
        {"sl_no": 4, "description": "Grants/contribution from other sources (Management)", "amount": "00.00"},
        {"sl_no": 5, "description": "Other sources (Income source generated from canteen rent and selling of scrap wood & Papers)", "amount": "00.00"},
        {"sl_no": 6, "description": "Budget sanctioned", "amount": "10,55,500.00"},
    ],
    "expenditure_items": [
        {"sl_no": 1, "description": "Regular staff salary", "amount": "8,97,79,010.00"},
        {"sl_no": 2, "description": "Maintenance cost", "amount": "20,52,446.00"},
        {"sl_no": 3, "description": "Consumable meterials", "amount": None},
        {"sl_no": 4, "description": "Expenses on seminar /Training Programs/ FDPs", "amount": ""},
        {"sl_no": 5, "description": "Annual Events expenses", "amount": None},
        {"sl_no": 6, "description": "Traveling allowances", "amount": "9500.00"},
        {"sl_no": 7, "description": "Service Postage and Telephone Charges130/131", "amount": "42000.00"},
        {"sl_no": 8, "description": "Water and Electricity Charges 130/133", "amount": "5,00,000.00"},
        {"sl_no": 9, "description": "Stationery and Consumbles/130/135", "amount": "90,000 00"},
        {"sl_no": 10, "description": "Administrative Charges/130/137", "amount": "18,000.00"},
        {"sl_no": 11, "description": "Internet Charges", "amount": "26000.00"},
        {"sl_no": 12, "description": "Other Payments290/297", "amount": "3,48,000.00"},
        {"sl_no": 13, "description": "Publications 160/161", "amount": "0.00"},
        {"sl_no": 14, "description": "Material Supplies 210/211", "amount": "6,000.00"},
        {"sl_no": 15, "description": "Prathibha Awards 340/344", "amount": "0.00"},
        {"sl_no": 16, "description": "Mobile service/cell charges130-139", "amount": "14,000.00"},
        {"sl_no": 17, "description": "Drugs&Medicines 210-212", "amount": "2000.00"},
    ],
})


def test_ocr_space_decimal_trap():
    assert _clean_money_str("90,000 00") == "90000.00"
    assert _clean_money_str("8,97,79,010.00") == "89779010.00"
    assert _clean_money_str("00.00") == "00.00"


def test_kakinada_five_auditor_checks(tmp_path: Path):
    parsed = _parse_structured_vision_json(
        raw_text=KAKINADA_RAW_JSON,
        doc_id="KAKINADA_22_23",
        source_filename="kakinada.jpg",
        engine_name="docling_ministral3_14b",
    )
    assert parsed is not None
    assert parsed["document_type"] == "income_expenditure_statement"
    assert len(parsed["transactions"]) == 23  # 6 income + 17 expenditure

    db = DatabaseManager(tmp_path / "ie_test.db")
    doc = DocumentIngestionService(db).ingest_dict(parsed, document_id="KAKINADA_22_23")

    res = analyze_income_expenditure(doc)

    # Test 1: Footing & Surplus Distortion
    foot = res["footing_and_surplus"]
    assert foot["calculated_income_total"] == "93057760.00"
    assert foot["income_footing_status"] == "PASS"
    assert foot["calculated_expenditure_total"] == "92886956.00"
    assert foot["printed_expenditure_total"] == "92148805.00"
    assert foot["expenditure_variance"] == "738151.00"
    assert foot["expenditure_footing_status"] == "FAIL"
    assert foot["computed_surplus"] == "170804.00"
    assert foot["printed_surplus"] == "908955.00"
    assert foot["surplus_overstatement"] == "738151.00"

    # Test 2: Blank NULL vs Explicit Zero & Space-Decimal Trap
    comp = res["completeness_and_ocr"]
    assert comp["blank_null_count"] == 3
    assert comp["explicit_zero_count"] == 5  # 3 income 00.00 + 2 expenditure 0.00
    assert len(comp["space_decimal_items"]) == 1
    assert comp["space_decimal_items"][0]["normalized_amount"] == "90000.00"

    # Test 3: Contra-Entry Stripping & True Operating Burn
    contra = res["contra_and_operating_ratios"]
    assert contra["contra_total"] == "89779010.00"
    assert contra["contra_entries"][0]["pct_of_total_income"] == "96.48"
    assert contra["contra_entries"][0]["pct_of_computed_expenditure"] == "96.65"
    assert contra["adjusted_non_salary_inflows"] == "3278750.00"
    assert contra["adjusted_non_salary_outflows"] == "3107946.00"
    assert contra["adjusted_net_surplus"] == "170804.00"
    assert contra["maintenance_cost"] == "2052446.00"
    assert contra["maintenance_pct_of_non_salary_expenditure"] == "66.04"
    assert contra["maintenance_pct_of_student_fees"] == "92.32"

    # Test 4: Opaque Lump-Sum Concentration
    lump = res["lump_sum_concentration"]
    assert lump["lump_sum_amount"] == "348000.00"
    assert lump["lump_sum_pct_of_non_salary_expenditure"] == "11.20"
    assert lump["comparison_basket_count"] == 8
    assert lump["comparison_basket_total"] == "207500.00"
    assert lump["excess_over_basket"] == "140500.00"
    assert lump["excess_pct_over_basket"] == "67.71"

    # Test 5: Bank Reconcilability & Revenue-Leakage Red Flag
    rec = res["reconcilability_and_leakage"]
    assert rec["bank_reconcilable"] is False
    assert rec["status"] == "MISSING_CASH_BASIS"
    assert len(rec["revenue_leakage_flags"]) == 1

    # End-to-end chat_turn routing on Income & Expenditure document
    pipe = BFSIAuditPipeline(db=db)
    pipe.process_existing("KAKINADA_22_23", profile_name="INCOME_EXPENDITURE_AUDIT")
    chat_res = pipe.chat_turn(
        prompt="Does the 2022-23 Income & Expenditure statement foot accurately?",
        document_id="KAKINADA_22_23",
        use_llm=False,
    )
    assert "Zero-Trust" in chat_res["route"]
    assert "93057760.00" in chat_res["answer"]
    assert "738151.00" in chat_res["answer"]
