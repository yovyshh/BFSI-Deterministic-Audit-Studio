"""Tests for LlamaServerClient helpers, BFSIAuditPipeline, and FastAPI Web UI endpoints."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from app.server import create_app
from config import SAMPLES_DIR
from extraction.docling_adapter import DoclingOCRAdapter
from extraction.table_extractor import TableExtractor
from integrations.llama_server_client import (
    LlamaServerClient,
    _clean_money_str,
    _parse_structured_vision_json,
    split_think_tags,
)
from pipeline.runner import BFSIAuditPipeline
from storage.database import DatabaseManager


def test_split_think_tags_variants():
    ans, thought = split_think_tags("[THINK]Step 1: verify totals.[/THINK]Final answer is 100.00.")
    assert ans == "Final answer is 100.00."
    assert thought == "Step 1: verify totals."

    ans2, thought2 = split_think_tags("<think>Checking balance</think>\nBalanced.")
    assert ans2 == "Balanced."
    assert thought2 == "Checking balance"

    ans3, thought3 = split_think_tags("Prefix [THINK]unclosed thought")
    assert ans3 == "Prefix"
    assert thought3 == "unclosed thought"

    ans4, thought4 = split_think_tags("Plain response without tags.")
    assert ans4 == "Plain response without tags."
    assert thought4 is None


def test_pipeline_end_to_end_isolated_db(tmp_path: Path):
    db = DatabaseManager(tmp_path / "test_pipeline.db")
    # Point to closed local port so health check cleanly reports offline -> deterministic mock
    offline_client = LlamaServerClient(base_url="http://127.0.0.1:19999")
    pipeline = BFSIAuditPipeline(db=db, llama_client=offline_client)

    res_valid = pipeline.ingest_and_process(SAMPLES_DIR / "valid_statement.json")
    assert res_valid["document_id"] == "STMT001"
    assert res_valid["run_summary"]["overall_audit_status"] == "PASS"
    assert len(res_valid["pipeline_steps"]) == 4

    q_res = pipeline.query_document("STMT001", "Does this statement reconcile?", use_llm=True)
    assert q_res["mode"] == "deterministic_mock"
    assert q_res["fallback_reason"] is not None
    assert q_res["grounded_answer"]["result_status"] == "PASS"
    assert q_res["grounded_answer"]["answer_status"] == "ANSWERED"

    pipeline.ingest_and_process(SAMPLES_DIR / "statement_a.json")
    pipeline.ingest_and_process(SAMPLES_DIR / "statement_b_conflicting.json")
    cmp_res = pipeline.compare_documents("BANK_A", "CASHBOOK_CONFLICT", use_llm=False)
    assert cmp_res["mode"] == "deterministic_mock"
    assert cmp_res["grounded_answer"]["grounded_data"]["comparison"]["conflicting_count"] >= 1


def test_fastapi_endpoints(tmp_path: Path):
    app = create_app(db_path=tmp_path / "test_api.db", llama_url="http://127.0.0.1:19999")
    client = TestClient(app)

    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "BFSI Deterministic Audit Studio" in r_home.text

    r_status = client.get("/api/status")
    assert r_status.status_code == 200
    status_data = r_status.json()
    assert "valid_statement.json" in status_data["samples"]
    assert status_data["llama_server"]["status"] == "offline"

    r_run = client.post(
        "/api/pipeline/run-sample",
        json={"filename": "valid_statement.json", "profile": "BANK_STATEMENT_INTEGRITY"},
    )
    assert r_run.status_code == 200
    assert r_run.json()["document_id"] == "STMT001"
    assert r_run.json()["run_summary"]["overall_audit_status"] == "PASS"

    r_docs = client.get("/api/documents")
    assert r_docs.status_code == 200
    assert len(r_docs.json()["documents"]) == 1

    r_detail = client.get("/api/documents/STMT001/detail")
    assert r_detail.status_code == 200
    assert r_detail.json()["financial_summary"]["total_credits"] == "45500.50"

    r_query = client.post(
        "/api/query",
        json={"document_id": "STMT001", "question": "What is the total deposit?", "use_llm": False},
    )
    assert r_query.status_code == 200
    assert "45500.50" in r_query.json()["grounded_answer"]["answer"]

    r_report = client.get("/api/documents/STMT001/report")
    assert r_report.status_code == 200
    assert "attachment" in r_report.headers.get("content-disposition", "")


def test_clean_money_str_and_structured_vision_json():
    assert _clean_money_str("₹4,50,000.00") == "450000.00"
    assert _clean_money_str("1,25,000.00") == "125000.00"
    assert _clean_money_str("—", default_zero=True) == "0.00"
    assert _clean_money_str("-", default_zero=False) is None

    fenced_json = """```json
    {
      "account_reference": "XXXX-XXXX-8842",
      "currency": "INR",
      "opening_balance": "₹4,50,000.00",
      "reported_closing_balance": "₹4,03,660.00",
      "transactions": [
        {"date": "01-Nov-2026", "description": "Opening Balance", "reference": "—", "debit": "—", "credit": "—", "running_balance": "4,50,000.00"},
        {"date": "03-Nov-2026", "description": "NEFT Inward", "reference": "UTR882910", "debit": "—", "credit": "1,25,000.00", "running_balance": "5,75,000.00"},
        {"date": "28-Nov-2026", "description": "Duplicate Charge", "reference": "POS-3319", "debit": "4,500.00", "credit": "—", "running_balance": "4,08,750.00"},
        {"date": "28-Nov-2026", "description": "Duplicate Charge", "reference": "POS-3319", "debit": "4,500.00", "credit": "—", "running_balance": "4,04,250.00"},
        {"date": "2026-11-30", "description": "Transaction Totals", "reference": null, "debit": "3,85,540.00", "credit": "2,89,200.00", "running_balance": "—"}
      ]
    }
    ```"""
    parsed = _parse_structured_vision_json(
        raw_text=fenced_json,
        doc_id="COASTAL_01",
        source_filename="Untitled.png",
        engine_name="ministral3_auditv4_vision",
    )
    assert parsed is not None
    assert parsed["opening_balance"] == "450000.00"
    assert parsed["reported_closing_balance"] == "403660.00"
    # Opening Balance and Transaction Totals skipped; both duplicate rows preserved
    assert len(parsed["transactions"]) == 3
    assert parsed["transactions"][0]["date"] == "2026-11-03"
    assert parsed["transactions"][0]["debit"] == "0.00"
    assert parsed["transactions"][0]["credit"] == "125000.00"
    assert parsed["transactions"][1]["reference"] == "POS-3319"
    assert parsed["transactions"][2]["reference"] == "POS-3319"


def test_table_extractor_accepts_dash_placeholders():
    lines = [
        {"page": 1, "text": "2026-11-03 | UTR882910 | NEFT Inward | — | 1,25,000.00 | 5,75,000.00", "confidence": 0.9},
        {"page": 1, "text": "2026-11-05 | CHQ-1041 | Vendor Payment | 18,500.00 | - | 5,56,500.00", "confidence": 0.9},
    ]
    txns = TableExtractor.parse_transaction_lines(lines, document_id="DOC1", currency="INR", extraction_method="ocr")
    assert len(txns) == 2
    assert txns[0]["debit"] == "0.00"
    assert txns[0]["credit"] == "125000.00"
    assert txns[1]["debit"] == "18500.00"
    assert txns[1]["credit"] == "0.00"


def test_docling_markdown_table_deterministic_parser():
    sample_md = """
## Account Details
Account Number: XXXX-XXXX-8842
Currency: INR
Opening Balance: ₹4,50,000.00
Closing Balance: ₹4,03,660.00

| Sr. No. | Date | Description | Reference / Cheque No. | Debit (₹) | Credit (₹) | Balance (₹) |
|---|---|---|---|---|---|---|
| 1 | 01-Nov-2026 | Opening Balance | | | | 4,50,000.00 |
| 2 | 03-Nov-2026 | NEFT Inward - Client Settlement | UTR882910 | | 1,25,000.00 | 5,75,000.00 |
| 3 | 30-Nov-2026 | Monthly Account Maintenance Fee | FEE-NOV | 590.00 | | 4,03,660.00 |
"""
    parsed = DoclingOCRAdapter._parse_markdown_deterministic(
        md_text=sample_md,
        doc_id="COASTAL_DOCLING",
        source_filename="coastal.png",
        engine_name="deterministic_table",
    )
    assert parsed is not None
    assert parsed["opening_balance"] == "450000.00"
    assert parsed["reported_closing_balance"] == "403660.00"
    assert len(parsed["transactions"]) == 2
    assert parsed["transactions"][0]["credit"] == "125000.00"
    assert parsed["transactions"][0]["debit"] == "0.00"
    assert parsed["transactions"][1]["debit"] == "590.00"
    assert parsed["transactions"][1]["credit"] == "0.00"


def test_unified_chat_endpoint_with_upload_and_rerouting(tmp_path: Path):
    app = create_app(db_path=tmp_path / "test_chat.db", llama_url="http://127.0.0.1:19999")
    client = TestClient(app)

    sample_file = SAMPLES_DIR / "valid_statement.json"
    with sample_file.open("rb") as fh:
        resp = client.post(
            "/api/chat",
            files={"file": ("valid_statement.json", fh, "application/json")},
            data={"prompt": "Does this statement reconcile?", "use_llm": "false"},
        )
    assert resp.status_code == 200
    body = resp.json()
    assert body["document_id"] == "STMT001"
    assert body["result_status"] == "PASS"
    assert body["answer_status"] == "ANSWERED"
    assert "total_ms" in body["timings"]
    assert "reconcil" in body["answer"].lower() or "127250.25" in body["answer"]

    # Second turn without re-uploading uses stored SQLite data
    resp2 = client.post(
        "/api/chat",
        data={"prompt": "What is the total deposit?", "document_id": "STMT001", "use_llm": "false"},
    )
    assert resp2.status_code == 200
    assert "45500.50" in resp2.json()["answer"]
