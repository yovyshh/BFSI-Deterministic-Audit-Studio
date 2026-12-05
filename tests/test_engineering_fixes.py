"""Regression tests for European numbers, Docling schedule quality gate, EXTRACTION_INVALID gate, unit-checked plans, and multi-page upload."""

from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path

from fastapi.testclient import TestClient

from app.server import create_app
from audit.rule_executor import PrecomputationPipeline
from extraction.docling_adapter import DoclingOCRAdapter
from ingestion.document_ingestion import DocumentIngestionService
from integrations.llama_server_client import _clean_money_str
from querying.zero_trust_qa import (
    PlanStep,
    ZeroTrustQAPipeline,
    ZeroTrustQueryPlan,
    execute_query_plan,
    validate_query_plan,
)
from schemas.normalizer import normalize_amount
from storage.database import DatabaseManager
from storage.document_repository import DocumentRepository
from storage.financial_repository import FinancialRepository


def test_european_and_non_numeric_normalization():
    assert normalize_amount("5.270.934,81").value == Decimal("5270934.81")
    assert normalize_amount("115.659.798,68").value == Decimal("115659798.68")
    assert normalize_amount("95.661,53").value == Decimal("95661.53")
    assert normalize_amount("12,50").value == Decimal("12.50")
    assert normalize_amount("5.270.934").value == Decimal("5270934")
    assert normalize_amount("90,000 00").value == Decimal("90000.00")

    nil_res = normalize_amount("NIL")
    assert nil_res.is_blank is True
    assert nil_res.value is None

    assert _clean_money_str("5.270.934,81") == "5270934.81"
    assert _clean_money_str("NIL", default_zero=False) is None
    assert _clean_money_str("Current Period (EUR)", default_zero=False) is None
    assert _clean_money_str("EUR million Prior Period (EUR)", default_zero=False) is None


def test_docling_schedule_subheader_eu_numbers_and_usability_gate():
    clean_eu_md = """
Alpenländische Hypothekenbank AG — EBA Pillar 3 / COREP EU OV1 (EUR)

| Sl. | Particulars | Current Period (EUR) | Prior Period (EUR) |
|---|---|---|---|
| 1 | Credit risk (excl. CCR) - Standardised | 4.324.442,35 | 4.100.000,00 |
| 2 | Credit risk (excl. CCR) - Foundation IRB | 5.270.934,81 | 6.212.450,18 |
| 3 | Large exposures in trading book | NIL | — |
"""
    parsed = DoclingOCRAdapter._parse_markdown_deterministic(
        md_text=clean_eu_md,
        doc_id="EU_OV1",
        source_filename="eu.png",
        engine_name="deterministic_table",
    )
    assert parsed is not None
    assert parsed["currency"] == "EUR"
    assert len(parsed["transactions"]) == 3
    assert parsed["transactions"][0]["amount"] == "4324442.35"
    assert parsed["transactions"][1]["amount"] == "5270934.81"
    assert parsed["transactions"][2]["is_blank_amount"] is True
    assert parsed["transactions"][2]["amount"] is None
    assert parsed["transactions"][2]["debit"] is None
    assert DoclingOCRAdapter._is_usable_schedule_extraction(parsed, clean_eu_md) is True

    mangled_md = """
| | EBA PILLAR 3 - 1 Credit risk (excl. CCR) - Standardised | EBA PILLAR 3 | EBA PILLAR 3 |
|---|---|---|---|
| 2 | Credit risk - Foundation IRB | Current Period (EUR) | Prior Period (EUR) |
| 3 | Credit risk - Advanced IRB | | |
"""
    mangled_parsed = DoclingOCRAdapter._parse_markdown_deterministic(
        md_text=mangled_md,
        doc_id="EU_MANGLED",
        source_filename="eu_bad.jpg",
        engine_name="deterministic_table",
    )
    assert DoclingOCRAdapter._is_usable_schedule_extraction(mangled_parsed, mangled_md) is False


def test_qa_gates_invalid_extraction_and_unit_mismatch(tmp_path: Path):
    db = DatabaseManager(tmp_path / "gate.db")
    bad_payload = {
        "document_id": "BAD_EXT",
        "document_type": "invoice_or_ledger",
        "currency": "EUR",
        "transactions": [
            {"transaction_id": "SCH_1", "section": "SCHEDULE", "description": "Row 1", "raw_amount_text": "bad_num"},
            {"transaction_id": "SCH_2", "section": "SCHEDULE", "description": "Row 2", "amount": None, "is_blank_amount": True},
            {"transaction_id": "SCH_3", "section": "SCHEDULE", "description": "Row 3", "amount": None, "is_blank_amount": True},
        ],
    }
    DocumentIngestionService(db).ingest_dict(bad_payload)
    PrecomputationPipeline(db).process_document("BAD_EXT")

    zt = ZeroTrustQAPipeline(db=db, llm_callable=None)
    res = zt.ask("BAD_EXT", "What is the total?")
    assert res["verifier_status"] == "NOT_IN_EVIDENCE"
    assert any("EXTRACTION_INVALID" in e for e in res["verifier_errors"])

    # Unit mismatch check: cannot subtract COUNT from CURRENCY
    good_payload = {
        "document_id": "GOOD_UNIT",
        "document_type": "invoice_or_ledger",
        "currency": "EUR",
        "transactions": [
            {"transaction_id": "SCH_1", "section": "SCHEDULE", "description": "Row 1", "debit": "100.00", "credit": "0.00", "amount": "100.00"},
            {"transaction_id": "SCH_2", "section": "SCHEDULE", "description": "Row 2", "debit": "200.00", "credit": "0.00", "amount": "200.00"},
        ],
    }
    DocumentIngestionService(db).ingest_dict(good_payload)
    PrecomputationPipeline(db).process_document("GOOD_UNIT")
    doc = DocumentRepository(db).get_document("GOOD_UNIT")
    summary = FinancialRepository(db).get_current_summary("GOOD_UNIT")

    bad_unit_plan = ZeroTrustQueryPlan(
        feasibility="ANSWERABLE",
        steps=[
            PlanStep(step_id="s1", op="select_rows", args={"section": "SCHEDULE"}),
            PlanStep(step_id="s2", op="sum_rows", args={"step_ref": "s1"}),
            PlanStep(step_id="s3", op="count_rows", args={"step_ref": "s1"}),
            PlanStep(step_id="s4", op="subtract", args={"left_ref": "s2", "right_ref": "s3"}),
        ],
    )
    errs = validate_query_plan(bad_unit_plan, doc, summary)
    assert any("UNIT_MISMATCH_ERROR" in e for e in errs)

    # Valid COUNT - COUNT stays formatted as integer count
    cnt_plan = ZeroTrustQueryPlan(
        feasibility="ANSWERABLE",
        steps=[
            PlanStep(step_id="s1", op="select_rows", args={"section": "SCHEDULE"}),
            PlanStep(step_id="s2", op="count_rows", args={"step_ref": "s1"}),
            PlanStep(step_id="s3", op="get_summary_metric", args={"metric_key": "missing_amount_transaction_count"}),
            PlanStep(step_id="s4", op="subtract", args={"left_ref": "s2", "right_ref": "s3"}),
        ],
    )
    assert validate_query_plan(cnt_plan, doc, summary) == []
    bundle = execute_query_plan(cnt_plan, doc, summary)
    m_diff = next(m for m in bundle.metrics if m.step_id == "s4")
    assert m_diff.value == "2"
    assert m_diff.formatted == "2"


def test_multipage_upload_merges_pages_in_chat(tmp_path: Path):
    app = create_app(db_path=tmp_path / "multi.db", llama_url="http://127.0.0.1:19999")
    client = TestClient(app)

    p1_md = b"| Sl. | Particulars | Amount (USD) |\n|---|---|---|\n| 1 | Asset A | 100.50 |\n"
    p2_md = b"| Sl. | Particulars | Amount (USD) |\n|---|---|---|\n| 2 | Asset B | 200.25 |\n"

    resp = client.post(
        "/api/chat",
        files=[
            ("files", ("pack_p1.md", p1_md, "text/markdown")),
            ("files", ("pack_p2.md", p2_md, "text/markdown")),
        ],
        data={"prompt": "What is the combined total?", "use_llm": "false"},
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["document_id"] == "PACK_P1"
    assert "300.75" in body["answer"]

    detail = client.get("/api/documents/PACK_P1/detail").json()
    txns = detail["transactions"]
    assert len(txns) == 2
    assert {t["row_uid"] for t in txns} == {"P1_SCH_0001", "P2_SCH_0001"}
    assert [t["source_page"] for t in txns] == [1, 2]
