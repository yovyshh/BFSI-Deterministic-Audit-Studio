"""
Phase 5 Mandatory Regression & Adversarial Test Suites (Suites A, B, C, D).

Covers:
  - Suite A: Bank Statement (BAL-002 PASS, RUN-001 PASS, BAL-001 FAIL, DUP-001 FAIL)
  - Suite B: Institutional Income & Expenditure (90,000 00 OCR repair, NULL vs 0.00,
             BAL-001 FAIL +738151.00, BAL-002 NOT_APPLICABLE, 4 executor formulas)
  - Suite C: Post-Generation Verifier & Fail-Closed Adversarial (faulty equation rejected,
             unresolved {{M99}} -> FALLBACK_DETERMINISTIC_ONLY, NOT_IN_EVIDENCE,
             FALSE_PREMISE, Subtotal double-count guard)
  - Suite D: SQLite Migration Safety (legacy DB upgraded cleanly via ALTER TABLE)
"""

from __future__ import annotations

import json
import sqlite3
from decimal import Decimal
from pathlib import Path

from audit.rule_executor import PrecomputationPipeline
from ingestion.document_ingestion import DocumentIngestionService
from querying.zero_trust_qa import (
    PlanStep,
    ZeroTrustQAPipeline,
    ZeroTrustQueryPlan,
    execute_query_plan,
    validate_query_plan,
    verify_generated_prose,
)
from schemas.normalizer import extract_account_code, normalize_amount
from storage.audit_repository import AuditRepository
from storage.database import DatabaseManager
from storage.document_repository import DocumentRepository
from storage.financial_repository import FinancialRepository
from storage.transaction_repository import TransactionRepository


# ---------------------------------------------------------------------------
# Suite A — Bank Statement Fixture
# ---------------------------------------------------------------------------

def test_suite_a_bank_statement(tmp_path: Path):
    db = DatabaseManager(tmp_path / "suite_a.db")
    payload = {
        "document_id": "SUITE_A_BANK",
        "document_type": "bank_statement",
        "currency": "INR",
        "opening_balance": "450000.00",
        "reported_closing_balance": "403660.00",
        "reported_total_credits": "289200.00",
        "reported_total_debits": "385540.00",
        "reported_transaction_count": None,
        "transactions": [
            {"transaction_id": "TXN_0001", "date": "2026-11-03", "description": "NEFT Inward", "reference": "UTR1", "debit": "0.00", "credit": "125000.00", "running_balance": "575000.00"},
            {"transaction_id": "TXN_0002", "date": "2026-11-05", "description": "Office Supplies", "reference": "CHQ1", "debit": "18500.00", "credit": "0.00", "running_balance": "556500.00"},
            {"transaction_id": "TXN_0003", "date": "2026-11-10", "description": "UPI Settlement", "reference": "UPI1", "debit": "0.00", "credit": "64200.00", "running_balance": "620700.00"},
            {"transaction_id": "TXN_0004", "date": "2026-11-14", "description": "Utility Bill", "reference": "ECS1", "debit": "12450.00", "credit": "0.00", "running_balance": "608250.00"},
            {"transaction_id": "TXN_0005", "date": "2026-11-18", "description": "Cash Deposit", "reference": "DEP1", "debit": "0.00", "credit": "50000.00", "running_balance": "658250.00"},
            {"transaction_id": "TXN_0006", "date": "2026-11-22", "description": "Payroll", "reference": "NEFT2", "debit": "210000.00", "credit": "0.00", "running_balance": "448250.00"},
            {"transaction_id": "TXN_0007", "date": "2026-11-25", "description": "Logistics", "reference": "CHQ2", "debit": "35000.00", "credit": "0.00", "running_balance": "413250.00"},
            {"transaction_id": "TXN_0008", "date": "2026-11-28", "description": "Duplicate Charge", "reference": "POS-3319", "debit": "4500.00", "credit": "0.00", "running_balance": "408750.00"},
            {"transaction_id": "TXN_0009", "date": "2026-11-28", "description": "Duplicate Charge", "reference": "POS-3319", "debit": "4500.00", "credit": "0.00", "running_balance": "404250.00"},
            {"transaction_id": "TXN_0010", "date": "2026-11-30", "description": "Maintenance Fee", "reference": "FEE1", "debit": "590.00", "credit": "0.00", "running_balance": "403660.00"},
        ],
    }
    DocumentIngestionService(db).ingest_dict(payload)
    run_sum, _, _, findings = PrecomputationPipeline(db).process_document(
        "SUITE_A_BANK",
        custom_rule_ids=["QUAL-001", "BAL-001", "BAL-002", "RUN-001", "DUP-001"],
    )
    by_rule = {f.rule_id: f for f in findings}

    assert by_rule["BAL-002"].status.value == "PASS"
    assert by_rule["RUN-001"].status.value == "PASS"
    assert by_rule["BAL-001"].status.value == "FAIL"
    assert by_rule["BAL-001"].variance["credits_variance"] == "-50000.00"
    assert by_rule["BAL-001"].variance["debits_variance"] == "-100000.00"
    assert "count_variance" not in by_rule["BAL-001"].variance
    assert by_rule["DUP-001"].status.value == "FAIL"
    assert by_rule["DUP-001"].calculated_values["exact_duplicates"][0]["count"] == 2
    assert run_sum.overall_audit_status.value == "FAIL"


# ---------------------------------------------------------------------------
# Suite B — Institutional Income & Expenditure Fixture
# ---------------------------------------------------------------------------

def _seed_suite_b_doc(db: DatabaseManager) -> None:
    norm_exp9 = normalize_amount("90,000 00")
    assert norm_exp9.value == Decimal("90000.00")
    assert "SPACE_DECIMAL_REPAIRED" in norm_exp9.warnings

    txns = [
        {"transaction_id": "INC_001", "row_uid": "INC_001", "sl_no": "1", "section": "INCOME", "date": "2023-03-31", "description": "Regular staff salary", "debit": "0.00", "credit": "89779010.00"},
        {"transaction_id": "INC_002", "row_uid": "INC_002", "sl_no": "2", "section": "INCOME", "date": "2023-03-31", "description": "Other fee/amount collected from students", "debit": "0.00", "credit": "2223250.00"},
        {"transaction_id": "INC_003", "row_uid": "INC_003", "sl_no": "3", "section": "INCOME", "date": "2023-03-31", "description": "Grant from Government/Private", "debit": "0.00", "credit": "0.00", "raw_amount_text": "00.00"},
        {"transaction_id": "INC_004", "row_uid": "INC_004", "sl_no": "4", "section": "INCOME", "date": "2023-03-31", "description": "Grants from Management", "debit": "0.00", "credit": "0.00", "raw_amount_text": "00.00"},
        {"transaction_id": "INC_005", "row_uid": "INC_005", "sl_no": "5", "section": "INCOME", "date": "2023-03-31", "description": "Other sources (canteen rent & scrap)", "debit": "0.00", "credit": "0.00", "raw_amount_text": "00.00"},
        {"transaction_id": "INC_006", "row_uid": "INC_006", "sl_no": "6", "section": "INCOME", "date": "2023-03-31", "description": "Budget sanctioned", "debit": "0.00", "credit": "1055500.00"},
        {"transaction_id": "EXP_001", "row_uid": "EXP_001", "sl_no": "1", "section": "EXPENDITURE", "date": "2023-03-31", "description": "Regular staff salary", "debit": "89779010.00", "credit": "0.00"},
        {"transaction_id": "EXP_002", "row_uid": "EXP_002", "sl_no": "2", "section": "EXPENDITURE", "date": "2023-03-31", "description": "Maintenance cost", "debit": "2052446.00", "credit": "0.00"},
        {"transaction_id": "EXP_003", "row_uid": "EXP_003", "sl_no": "3", "section": "EXPENDITURE", "date": "2023-03-31", "description": "Consumable materials", "debit": None, "credit": None, "is_blank_amount": True},
        {"transaction_id": "EXP_004", "row_uid": "EXP_004", "sl_no": "4", "section": "EXPENDITURE", "date": "2023-03-31", "description": "Seminar / Training Programs", "debit": None, "credit": None, "is_blank_amount": True},
        {"transaction_id": "EXP_005", "row_uid": "EXP_005", "sl_no": "5", "section": "EXPENDITURE", "date": "2023-03-31", "description": "Annual Events expenses", "debit": None, "credit": None, "is_blank_amount": True},
        {"transaction_id": "EXP_006", "row_uid": "EXP_006", "sl_no": "6", "section": "EXPENDITURE", "date": "2023-03-31", "description": "Traveling allowances", "debit": "9500.00", "credit": "0.00"},
        {"transaction_id": "EXP_007", "row_uid": "EXP_007", "sl_no": "7", "section": "EXPENDITURE", "date": "2023-03-31", "description": "Service Postage and Telephone Charges 130/131", "debit": "42000.00", "credit": "0.00"},
        {"transaction_id": "EXP_008", "row_uid": "EXP_008", "sl_no": "8", "section": "EXPENDITURE", "date": "2023-03-31", "description": "Water and Electricity Charges 130/133", "debit": "500000.00", "credit": "0.00"},
        {"transaction_id": "EXP_009", "row_uid": "EXP_009", "sl_no": "9", "section": "EXPENDITURE", "date": "2023-03-31", "description": "Stationery and Consumables 130/135", "debit": str(norm_exp9.value), "credit": "0.00", "raw_amount_text": "90,000 00"},
        {"transaction_id": "EXP_010", "row_uid": "EXP_010", "sl_no": "10", "section": "EXPENDITURE", "date": "2023-03-31", "description": "Administrative Charges 130/137", "debit": "18000.00", "credit": "0.00"},
        {"transaction_id": "EXP_011", "row_uid": "EXP_011", "sl_no": "11", "section": "EXPENDITURE", "date": "2023-03-31", "description": "Internet Charges", "debit": "26000.00", "credit": "0.00"},
        {"transaction_id": "EXP_012", "row_uid": "EXP_012", "sl_no": "12", "section": "EXPENDITURE", "date": "2023-03-31", "description": "Other Payments 290/297", "debit": "348000.00", "credit": "0.00"},
        {"transaction_id": "EXP_013", "row_uid": "EXP_013", "sl_no": "13", "section": "EXPENDITURE", "date": "2023-03-31", "description": "Publications 160/161", "debit": "0.00", "credit": "0.00", "raw_amount_text": "0.00"},
        {"transaction_id": "EXP_014", "row_uid": "EXP_014", "sl_no": "14", "section": "EXPENDITURE", "date": "2023-03-31", "description": "Material Supplies 210/211", "debit": "6000.00", "credit": "0.00"},
        {"transaction_id": "EXP_015", "row_uid": "EXP_015", "sl_no": "15", "section": "EXPENDITURE", "date": "2023-03-31", "description": "Prathibha Awards 340/344", "debit": "0.00", "credit": "0.00", "raw_amount_text": "0.00"},
        {"transaction_id": "EXP_016", "row_uid": "EXP_016", "sl_no": "16", "section": "EXPENDITURE", "date": "2023-03-31", "description": "Mobile service/cell charges 130-139", "debit": "14000.00", "credit": "0.00"},
        {"transaction_id": "EXP_017", "row_uid": "EXP_017", "sl_no": "17", "section": "EXPENDITURE", "date": "2023-03-31", "description": "Drugs&Medicines 210-212", "debit": "2000.00", "credit": "0.00"},
    ]
    payload = {
        "document_id": "SUITE_B_IE",
        "document_type": "income_expenditure_statement",
        "document_profile": "INCOME_EXPENDITURE",
        "currency": "INR",
        "reported_total_credits": "93057760.00",
        "reported_total_debits": "92148805.00",
        "transactions": txns,
    }
    DocumentIngestionService(db).ingest_dict(payload)
    PrecomputationPipeline(db).process_document("SUITE_B_IE", profile_name="INCOME_EXPENDITURE_AUDIT")


def test_suite_b_income_expenditure_and_executor(tmp_path: Path):
    db = DatabaseManager(tmp_path / "suite_b.db")
    _seed_suite_b_doc(db)

    doc = DocumentRepository(db).get_document("SUITE_B_IE")
    summary = FinancialRepository(db).get_current_summary("SUITE_B_IE")
    findings = AuditRepository(db).get_current_findings("SUITE_B_IE")
    by_rule = {f["rule_id"]: f for f in findings}

    exp9 = next(t for t in doc.transactions if t.row_uid == "EXP_009")
    assert exp9.debit == Decimal("90000.00")
    assert "SPACE_DECIMAL_REPAIRED" in exp9.normalization_warnings
    assert exp9.account_code == "130/135"

    exp3 = next(t for t in doc.transactions if t.row_uid == "EXP_003")
    exp13 = next(t for t in doc.transactions if t.row_uid == "EXP_013")
    assert exp3.is_blank_amount is True
    assert exp13.is_blank_amount is False

    assert by_rule["BAL-001"]["status"] == "FAIL"
    assert by_rule["BAL-001"]["variance"]["debits_variance"] == "738151.00"
    assert by_rule["BAL-001"]["variance"]["debits_variance_direction"] == "REPORTED_UNDERSTATED"
    assert by_rule["BAL-002"]["status"] == "NOT_APPLICABLE"

    assert summary["calculated_net_movement"] == "170804.00"
    assert summary["reported_net_movement_implied"] == "908955.00"
    assert summary["net_movement_distortion"] == "738151.00"

    # Executor formula verification
    plan = ZeroTrustQueryPlan(
        feasibility="ANSWERABLE",
        steps=[
            PlanStep(step_id="inc6", op="get_row_amount", args={"row_uid": "INC_006"}),
            PlanStep(step_id="sel_exp6_17", op="select_rows", args={"section": "EXPENDITURE", "sl_no_range": [6, 17]}),
            PlanStep(step_id="sum_exp6_17", op="sum_rows", args={"step_ref": "sel_exp6_17"}),
            PlanStep(step_id="diff_budget", op="subtract", args={"left_ref": "inc6", "right_ref": "sum_exp6_17"}),
            PlanStep(step_id="inc2", op="get_row_amount", args={"row_uid": "INC_002"}),
            PlanStep(step_id="exp2", op="get_row_amount", args={"row_uid": "EXP_002"}),
            PlanStep(step_id="diff_fee_maint", op="subtract", args={"left_ref": "inc2", "right_ref": "exp2"}),
            PlanStep(step_id="non_sal_exp", op="get_summary_metric", args={"metric_key": "non_contra_expenditure"}),
            PlanStep(step_id="maint_pct", op="ratio_pct", args={"numerator_ref": "exp2", "denominator_ref": "non_sal_exp"}),
            PlanStep(step_id="exp12", op="get_row_amount", args={"row_uid": "EXP_012"}),
            PlanStep(step_id="sel_8_ops", op="select_rows", args={"row_uids": ["EXP_006", "EXP_007", "EXP_009", "EXP_010", "EXP_011", "EXP_014", "EXP_016", "EXP_017"]}),
            PlanStep(step_id="sum_8_ops", op="sum_rows", args={"step_ref": "sel_8_ops"}),
            PlanStep(step_id="diff_lump", op="subtract", args={"left_ref": "exp12", "right_ref": "sum_8_ops"}),
        ],
    )
    bundle = execute_query_plan(plan, doc, summary)
    by_step = {m.step_id: m.value for m in bundle.metrics}
    assert by_step["diff_budget"] == "0.00"
    assert by_step["diff_fee_maint"] == "170804.00"
    assert by_step["maint_pct"] == "66.04"
    assert by_step["sum_8_ops"] == "207500.00"
    assert by_step["diff_lump"] == "140500.00"


# ---------------------------------------------------------------------------
# Suite C — Post-Generation Verifier & Fail-Closed Adversarial Tests
# ---------------------------------------------------------------------------

def test_suite_c_adversarial_verifier_and_fail_closed(tmp_path: Path):
    db = DatabaseManager(tmp_path / "suite_c.db")
    _seed_suite_b_doc(db)
    doc = DocumentRepository(db).get_document("SUITE_B_IE")
    summary = FinancialRepository(db).get_current_summary("SUITE_B_IE")
    audit_run = AuditRepository(db).get_current_audit_run("SUITE_B_IE")
    findings = AuditRepository(db).get_current_findings("SUITE_B_IE")
    bundle = execute_query_plan(
        ZeroTrustQueryPlan(feasibility="ANSWERABLE", steps=[PlanStep(step_id="s1", op="get_summary_metric", args={"metric_key": "calculated_net_movement"})]),
        doc,
        summary,
    )

    # 1. Faulty arithmetic equation rejected even though all 3 numbers exist in JSON
    errs = verify_generated_prose(
        "The surplus is ₹93,057,760.00 - ₹92,148,805.00 = ₹1,70,804.00.",
        bundle, doc, summary, audit_run=audit_run, findings=findings,
    )
    assert any("False arithmetic equation" in e for e in errs)

    # 2. Unresolved {{M99}} or ungrounded number triggers FALLBACK_DETERMINISTIC_ONLY
    def _bad_llm(sys_p: str, usr_p: str, schema) -> str:
        if schema is not None:
            return json.dumps({"feasibility": "ANSWERABLE", "steps": [{"step_id": "s1", "op": "get_summary_metric", "args": {"metric_key": "calculated_net_movement"}}]})
        return "The verified surplus is {{M99}} and hallucinated fee is 999999.00."

    zt = ZeroTrustQAPipeline(db=db, llm_callable=_bad_llm)
    res = zt.ask("SUITE_B_IE", "What is the net surplus?")
    assert res["verifier_status"] == "FALLBACK_DETERMINISTIC_ONLY"
    assert "999999.00" not in res["answer"]

    # 3. Closing bank balance on INCOME_EXPENDITURE -> NOT_IN_EVIDENCE
    zt_offline = ZeroTrustQAPipeline(db=db, llm_callable=None)
    res_nie = zt_offline.ask("SUITE_B_IE", "What is the closing bank balance?")
    assert res_nie["verifier_status"] == "NOT_IN_EVIDENCE"
    assert "NOT_IN_EVIDENCE" in res_nie["answer"]

    # 4. False-premise question on Suite A (BAL-002 == PASS)
    test_suite_a_bank_statement(tmp_path / "sub_a")
    db_a = DatabaseManager(tmp_path / "sub_a" / "suite_a.db")
    res_fp = ZeroTrustQAPipeline(db=db_a, llm_callable=None).ask("SUITE_A_BANK", "Why did BAL-002 fail on Suite A?")
    assert res_fp["execution_bundle"]["feasibility"] == "FALSE_PREMISE"

    # 5. Subtotal row excluded from BAL-001 and Q&A executor
    sub_payload = {
        "document_id": "SUBTOTAL_DOC",
        "document_type": "income_expenditure_statement",
        "currency": "INR",
        "reported_total_credits": "1000.00",
        "reported_total_debits": "400.00",
        "transactions": [
            {"transaction_id": "INC_1", "section": "INCOME", "date": "2023-03-31", "description": "Fee", "debit": "0.00", "credit": "1000.00"},
            {"transaction_id": "EXP_1", "section": "EXPENDITURE", "date": "2023-03-31", "description": "Paper", "debit": "400.00", "credit": "0.00"},
            {"transaction_id": "EXP_SUB", "section": "EXPENDITURE", "date": "2023-03-31", "description": "Subtotal Expenditure", "debit": "400.00", "credit": "0.00", "is_subtotal_row": True},
        ],
    }
    DocumentIngestionService(db).ingest_dict(sub_payload)
    run_sub, sum_sub, _, f_sub = PrecomputationPipeline(db).process_document("SUBTOTAL_DOC", profile_name="INCOME_EXPENDITURE_AUDIT")
    assert str(sum_sub.total_debits) == "400.00"
    assert next(f for f in f_sub if f.rule_id == "BAL-001").status.value == "PASS"


# ---------------------------------------------------------------------------
# Suite D — SQLite Migration Safety Test
# ---------------------------------------------------------------------------

def test_suite_d_legacy_sqlite_migration(tmp_path: Path):
    legacy_path = tmp_path / "legacy.db"
    conn = sqlite3.connect(str(legacy_path))
    conn.executescript(
        """
        CREATE TABLE documents (
            document_id TEXT PRIMARY KEY, statement_id TEXT NOT NULL, document_type TEXT NOT NULL,
            account_reference TEXT NOT NULL, currency TEXT NOT NULL, current_version INTEGER NOT NULL DEFAULT 1,
            processing_status TEXT NOT NULL DEFAULT 'INGESTED', extraction_status TEXT NOT NULL DEFAULT 'ACCEPTABLE',
            data_quality_status TEXT NOT NULL DEFAULT 'COMPLETE', created_at_utc TEXT NOT NULL, updated_at_utc TEXT NOT NULL
        );
        CREATE TABLE document_versions (
            document_id TEXT NOT NULL, version INTEGER NOT NULL, content_hash TEXT NOT NULL,
            source_filename TEXT, extraction_method TEXT NOT NULL, statement_period TEXT,
            opening_balance TEXT, reported_closing_balance TEXT, reported_total_credits TEXT,
            reported_total_debits TEXT, reported_transaction_count INTEGER, expected_references_json TEXT,
            metadata_json TEXT, raw_document_json TEXT NOT NULL, is_current INTEGER NOT NULL DEFAULT 1,
            ingested_at_utc TEXT NOT NULL, PRIMARY KEY (document_id, version)
        );
        CREATE TABLE transactions (
            id INTEGER PRIMARY KEY AUTOINCREMENT, document_id TEXT NOT NULL, document_version INTEGER NOT NULL,
            transaction_id TEXT NOT NULL, txn_date TEXT NOT NULL, description TEXT NOT NULL, reference TEXT,
            debit TEXT, credit TEXT, running_balance TEXT, currency TEXT, source_page INTEGER,
            source_bbox_json TEXT, raw_extracted_text TEXT, extraction_method TEXT NOT NULL,
            extraction_confidence REAL, raw_fields_json TEXT
        );
        INSERT INTO documents VALUES ('LEGACY_1', 'LEGACY_1', 'bank_statement', 'X1', 'INR', 1, 'PROCESSED', 'ACCEPTABLE', 'COMPLETE', '2026-01-01', '2026-01-01');
        INSERT INTO document_versions VALUES ('LEGACY_1', 1, 'abc', 'old.json', 'structured_json', NULL, '100.00', '150.00', '50.00', '0.00', 1, NULL, '{}', '{"document_id":"LEGACY_1","currency":"INR","opening_balance":"100.00","reported_closing_balance":"150.00","transactions":[{"transaction_id":"T1","date":"2026-01-01","description":"Dep","debit":"0.00","credit":"50.00"}]}', 1, '2026-01-01');
        INSERT INTO transactions (document_id, document_version, transaction_id, txn_date, description, debit, credit, currency, extraction_method) VALUES ('LEGACY_1', 1, 'T1', '2026-01-01', 'Dep', '0.00', '50.00', 'INR', 'structured_json');
        """
    )
    conn.commit()
    conn.close()

    # Run migrations via DatabaseManager
    db = DatabaseManager(legacy_path)
    old_doc = DocumentRepository(db).get_document("LEGACY_1")
    old_txns = TransactionRepository(db).get_transactions("LEGACY_1")
    assert old_doc is not None
    assert len(old_txns) == 1
    assert old_txns[0].row_uid == "T1"
    # New document can be ingested cleanly alongside legacy data
    DocumentIngestionService(db).ingest_dict({"document_id": "NEW_1", "currency": "INR", "transactions": []})
    assert len(DocumentRepository(db).list_documents()) == 2


# ---------------------------------------------------------------------------
# Phase 6 — Account Code, Test 7 Dynamic Execution & Verifier Tests
# ---------------------------------------------------------------------------

def test_account_code_parser_unit_cases():
    cases = [
        ("Service Postage and Telephone Charges130/131", "130/131", "130"),
        ("Stationery and Consumbles/130/135", "130/135", "130"),
        ("Mobile service/cell charges130-139", "130-139", "130"),
        ("Other Payments290/297", "290/297", "290"),
        ("Drugs&Medicines 210-212", "210-212", "210"),
        ("Internet Charges", None, None),
        ("Traveling allowances", None, None),
    ]
    for raw, exp_code, exp_prefix in cases:
        _, code, prefix = extract_account_code(raw)
        assert code == exp_code
        assert prefix == exp_prefix


def test_test7_dynamic_query_and_unseen_210_series(tmp_path: Path):
    db = DatabaseManager(tmp_path / "test7.db")
    _seed_suite_b_doc(db)
    doc = DocumentRepository(db).get_document("SUITE_B_IE")
    summary = FinancialRepository(db).get_current_summary("SUITE_B_IE")

    # Test 7: 130-series, coded vs uncoded in Exp #6-#17, and share of INC_006
    plan_t7 = ZeroTrustQueryPlan(
        feasibility="ANSWERABLE",
        steps=[
            PlanStep(step_id="sel_130", op="select_rows", args={"section": "EXPENDITURE", "account_code_prefix": "130"}),
            PlanStep(step_id="sum_130", op="sum_rows", args={"step_ref": "sel_130"}),
            PlanStep(step_id="inc6", op="get_row_amount", args={"row_uid": "INC_006"}),
            PlanStep(step_id="pct_130", op="ratio_pct", args={"numerator_ref": "sum_130", "denominator_ref": "inc6"}),
            PlanStep(step_id="sel_coded", op="select_rows", args={"section": "EXPENDITURE", "sl_no_range": [6, 17], "has_account_code": True}),
            PlanStep(step_id="sum_coded", op="sum_rows", args={"step_ref": "sel_coded"}),
            PlanStep(step_id="pct_coded", op="ratio_pct", args={"numerator_ref": "sum_coded", "denominator_ref": "inc6"}),
            PlanStep(step_id="sel_uncoded", op="select_rows", args={"section": "EXPENDITURE", "sl_no_range": [6, 17], "has_account_code": False}),
            PlanStep(step_id="sum_uncoded", op="sum_rows", args={"step_ref": "sel_uncoded"}),
            PlanStep(step_id="pct_uncoded", op="ratio_pct", args={"numerator_ref": "sum_uncoded", "denominator_ref": "inc6"}),
        ],
    )
    bundle = execute_query_plan(plan_t7, doc, summary)
    by_step = {m.step_id: m for m in bundle.metrics}

    assert by_step["sum_130"].source_row_uids == ["EXP_007", "EXP_008", "EXP_009", "EXP_010", "EXP_016"]
    assert Decimal(by_step["sum_130"].value) == Decimal("664000.00")
    assert Decimal(by_step["pct_130"].value) == Decimal("62.91")

    assert len(by_step["sum_coded"].source_row_uids) == 10
    assert Decimal(by_step["sum_coded"].value) == Decimal("1020000.00")
    assert Decimal(by_step["pct_coded"].value) == Decimal("96.64")

    assert by_step["sum_uncoded"].source_row_uids == ["EXP_006", "EXP_011"]
    assert Decimal(by_step["sum_uncoded"].value) == Decimal("35500.00")
    assert Decimal(by_step["pct_uncoded"].value) == Decimal("3.36")

    # Unseen Generalization: 210-series (#14 + #17) as % of Maintenance cost (#2)
    plan_210 = ZeroTrustQueryPlan(
        feasibility="ANSWERABLE",
        steps=[
            PlanStep(step_id="sel_210", op="select_rows", args={"section": "EXPENDITURE", "account_code_prefix": "210"}),
            PlanStep(step_id="sum_210", op="sum_rows", args={"step_ref": "sel_210"}),
            PlanStep(step_id="exp2", op="get_row_amount", args={"row_uid": "EXP_002"}),
            PlanStep(step_id="pct_210", op="ratio_pct", args={"numerator_ref": "sum_210", "denominator_ref": "exp2"}),
        ],
    )
    b210 = execute_query_plan(plan_210, doc, summary)
    m210 = {m.step_id: Decimal(m.value) for m in b210.metrics}
    assert m210["sum_210"] == Decimal("8000.00")
    assert m210["pct_210"] == Decimal("0.39")


def test_verifier_rejects_broken_130_output_and_row_binding_violation(tmp_path: Path):
    db = DatabaseManager(tmp_path / "adv.db")
    _seed_suite_b_doc(db)
    doc = DocumentRepository(db).get_document("SUITE_B_IE")
    summary = FinancialRepository(db).get_current_summary("SUITE_B_IE")
    audit_run = AuditRepository(db).get_current_audit_run("SUITE_B_IE")
    findings = AuditRepository(db).get_current_findings("SUITE_B_IE")

    bundle = execute_query_plan(
        ZeroTrustQueryPlan(feasibility="ANSWERABLE", steps=[PlanStep(step_id="inc6", op="get_row_amount", args={"row_uid": "INC_006"})]),
        doc,
        summary,
    )

    # 1. Exact broken equation from earlier run rejected by both Numeric Grounding and Equation Verifier
    broken_text = "156,000.00 / 93,057,760.00 * 100 = 0.1674%"
    errs = verify_generated_prose(broken_text, bundle, doc, summary, audit_run=audit_run, findings=findings)
    assert any("False arithmetic equation" in e for e in errs)
    assert any("Ungrounded numeric value" in e for e in errs)

    def _broken_llm(sys_p: str, usr_p: str, schema) -> str:
        if schema is not None:
            return json.dumps({"feasibility": "ANSWERABLE", "steps": [{"step_id": "inc6", "op": "get_row_amount", "args": {"row_uid": "INC_006"}}]})
        return broken_text

    zt_res = ZeroTrustQAPipeline(db=db, llm_callable=_broken_llm).ask("SUITE_B_IE", "What share of Income #6 is 130-series?")
    assert zt_res["verifier_status"] == "FALLBACK_DETERMINISTIC_ONLY"

    # 2. Row-Reference Binding Guard rejects grand-total substitution for "Income #6"
    bad_plan = ZeroTrustQueryPlan(
        feasibility="ANSWERABLE",
        steps=[PlanStep(step_id="gt", op="get_summary_metric", args={"metric_key": "calculated_total_income"})],
    )
    bind_errs = validate_query_plan(bad_plan, doc, summary, question="What is the percentage of Income #6 consumed?")
    assert any("ROW_BINDING_VIOLATION" in e for e in bind_errs)
