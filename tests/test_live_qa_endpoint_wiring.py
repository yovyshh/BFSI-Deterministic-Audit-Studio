"""
HTTP-Level Integration Tests for Live Q&A Endpoint Wiring (TestClient).

Verifies that:
  1. Both live UI endpoints (`POST /api/query` and `POST /api/chat`) route
     document-scoped queries through ZeroTrustQAPipeline (never legacy 5C
     or domain_taxonomy `basel_cet1`).
  2. `select_rows` numeric threshold (`strict_gt`, `strict_lt`) and
     completeness (`only_blanks`, `only_explicit_zeros`) filters execute
     deterministically in Python Decimal on the full Kakinada fixture.
  3. Truncated Stage 3 LLM responses (`finish_reason="length"`) trigger
     `FALLBACK_DETERMINISTIC_ONLY` with complete verified numbers.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi.testclient import TestClient

from app.server import create_app
from integrations.llama_server_client import LlamaChatResult, LlamaServerClient, _parse_structured_vision_json
from tests.test_income_expenditure import KAKINADA_RAW_JSON

TEST9_PROMPT = (
    "List all non-zero expenditure items strictly under ₹50,000.00, "
    "compute their combined total, state how many expenditure rows were excluded "
    "because they are blank versus explicitly printed as ₹0.00, and calculate "
    "what percentage of the ₹7,38,151.00 expenditure footing discrepancy those "
    "small-ticket items represent."
)


def _kakinada_fixture() -> Dict[str, Any]:
    parsed = _parse_structured_vision_json(KAKINADA_RAW_JSON, "KAKINADA_TEST9", "kakinada.json", "test")
    parsed["document_id"] = "KAKINADA_TEST9"
    return parsed


def _test9_plan_json() -> str:
    return json.dumps({
        "feasibility": "ANSWERABLE",
        "missing_evidence": [],
        "false_premise_notes": [],
        "steps": [
            {"step_id": "s_small", "op": "select_rows", "args": {"section": "EXPENDITURE", "strict_gt": "0", "strict_lt": "50000.00"}},
            {"step_id": "s_small_sum", "op": "sum_rows", "args": {"step_ref": "s_small"}},
            {"step_id": "s_blanks", "op": "select_rows", "args": {"section": "EXPENDITURE", "only_blanks": True}},
            {"step_id": "s_blanks_cnt", "op": "count_rows", "args": {"step_ref": "s_blanks"}},
            {"step_id": "s_zeros", "op": "select_rows", "args": {"section": "EXPENDITURE", "only_explicit_zeros": True}},
            {"step_id": "s_zeros_cnt", "op": "count_rows", "args": {"step_ref": "s_zeros"}},
            {"step_id": "s_calc_exp", "op": "get_summary_metric", "args": {"metric_key": "total_debits"}},
            {"step_id": "s_rep_exp", "op": "get_summary_metric", "args": {"metric_key": "reported_total_debits"}},
            {"step_id": "s_disc", "op": "subtract", "args": {"left_ref": "s_calc_exp", "right_ref": "s_rep_exp"}},
            {"step_id": "s_pct", "op": "ratio_pct", "args": {"numerator_ref": "s_small_sum", "denominator_ref": "s_disc"}},
        ],
    })


def _setup_client_with_kakinada(tmp_path: Path) -> TestClient:
    app = create_app(db_path=tmp_path / "live_qa.db", llama_url="http://127.0.0.1:19999")
    client = TestClient(app)
    fixture_bytes = json.dumps(_kakinada_fixture()).encode("utf-8")
    up = client.post(
        "/api/pipeline/upload",
        files={"file": ("kakinada.json", fixture_bytes, "application/json")},
        data={"document_id": "KAKINADA_TEST9", "profile": "INCOME_EXPENDITURE_AUDIT", "use_vision_ocr": "false"},
    )
    assert up.status_code == 200, up.text
    return client


def _assert_test9_bundle(body: Dict[str, Any]) -> None:
    raw_dump = json.dumps(body)
    assert "basel_cet1" not in raw_dump
    assert "lump_sum_concentration" not in raw_dump
    assert body["verification_status"] in {"VERIFIED_PASS", "REPAIRED_PASS", "FALLBACK_DETERMINISTIC_ONLY"}

    bundle = body["verified_execution_bundle"]
    ev_rows = bundle["evidence_rows"]
    small_rows = [
        r for r in ev_rows
        if r["section"] == "EXPENDITURE" and not r["is_blank_amount"] and r["amount"] not in (None, "0.00")
    ]
    assert [r["sl_no"] for r in small_rows] == ["6", "7", "10", "11", "14", "16", "17"]

    blank_rows = [r for r in ev_rows if r["section"] == "EXPENDITURE" and r["is_blank_amount"]]
    assert [r["sl_no"] for r in blank_rows] == ["3", "4", "5"]

    zero_rows = [
        r for r in ev_rows
        if r["section"] == "EXPENDITURE" and not r["is_blank_amount"] and r["amount"] == "0.00"
    ]
    assert [r["sl_no"] for r in zero_rows] == ["13", "15"]

    metric_vals = {m["step_id"]: m["value"] for m in bundle["metrics"]}
    assert metric_vals["s_small_sum"] == "117500.00"
    assert metric_vals["s_blanks_cnt"] == "3"
    assert metric_vals["s_zeros_cnt"] == "2"
    assert metric_vals["s_disc"] == "738151.00"
    assert metric_vals["s_pct"] == "15.92"


def test_live_qa_endpoints_test9_verified_pass(tmp_path: Path, monkeypatch):
    client = _setup_client_with_kakinada(tmp_path)

    monkeypatch.setattr(LlamaServerClient, "health", lambda self: {"status": "online", "http_status": 200, "detail": "mock"})

    def _mock_chat(
        self,
        messages: List[Dict[str, Any]],
        temperature: float = 0.2,
        max_tokens: int = 1536,
        timeout: float = 180.0,
        response_format: Optional[Dict[str, Any]] = None,
    ) -> LlamaChatResult:
        if response_format is not None:
            return LlamaChatResult(content=_test9_plan_json(), finish_reason="stop")
        return LlamaChatResult(
            content=(
                "The 7 non-zero expenditure items strictly under the threshold total {{M1}}. "
                "Excluded {{M2}} blank rows (#3, #4, #5) and {{M3}} explicit zero rows (#13, #15). "
                "These items represent {{M7}} of the {{M6}} expenditure footing discrepancy."
            ),
            finish_reason="stop",
        )

    monkeypatch.setattr(LlamaServerClient, "chat", _mock_chat)

    # 1. Hit Evidence-Grounded Q&A endpoint (/api/query)
    res_q = client.post(
        "/api/query",
        json={"document_id": "KAKINADA_TEST9", "question": TEST9_PROMPT, "use_llm": True},
    )
    assert res_q.status_code == 200, res_q.text
    body_q = res_q.json()
    assert body_q["verification_status"] == "VERIFIED_PASS"
    _assert_test9_bundle(body_q)
    assert "117500.00" in body_q["grounded_answer"]["answer"]
    assert "15.92%" in body_q["grounded_answer"]["answer"]

    # 2. Hit Unified Audit Chat endpoint (/api/chat) with the same prompt containing "strictly"
    res_c = client.post(
        "/api/chat",
        data={"document_id": "KAKINADA_TEST9", "prompt": TEST9_PROMPT, "use_llm": "true"},
    )
    assert res_c.status_code == 200, res_c.text
    body_c = res_c.json()
    assert body_c["verification_status"] == "VERIFIED_PASS"
    assert "Zero-Trust" in body_c["route"]
    _assert_test9_bundle(body_c)


def test_live_qa_endpoint_truncation_triggers_deterministic_fallback(tmp_path: Path, monkeypatch):
    client = _setup_client_with_kakinada(tmp_path)

    monkeypatch.setattr(LlamaServerClient, "health", lambda self: {"status": "online", "http_status": 200, "detail": "mock"})

    def _mock_truncated_chat(
        self,
        messages: List[Dict[str, Any]],
        temperature: float = 0.2,
        max_tokens: int = 1536,
        timeout: float = 180.0,
        response_format: Optional[Dict[str, Any]] = None,
    ) -> LlamaChatResult:
        if response_format is not None:
            return LlamaChatResult(content=_test9_plan_json(), finish_reason="stop")
        return LlamaChatResult(
            content="1. Verify if missing amounts (e.g.,",
            finish_reason="length",
        )

    monkeypatch.setattr(LlamaServerClient, "chat", _mock_truncated_chat)

    res_q = client.post(
        "/api/query",
        json={"document_id": "KAKINADA_TEST9", "question": TEST9_PROMPT, "use_llm": True},
    )
    assert res_q.status_code == 200, res_q.text
    body_q = res_q.json()
    assert body_q["verification_status"] == "FALLBACK_DETERMINISTIC_ONLY"
    _assert_test9_bundle(body_q)
    assert "117500.00" in body_q["grounded_answer"]["answer"]
    assert "15.92%" in body_q["grounded_answer"]["answer"]


def test_pasted_markdown_table_auto_ingests_in_chat_stream(tmp_path: Path):
    app = create_app(db_path=tmp_path / "pasted_stream.db", llama_url="http://127.0.0.1:19999")
    client = TestClient(app)

    pasted_md = (
        "Does this statement reconcile?\n\n"
        "Account Number: XXXX-9901\n"
        "Currency: INR\n"
        "Opening Balance: 10000.00\n"
        "Closing Balance: 15000.00\n\n"
        "| Date | Description | Reference | Debit | Credit | Balance |\n"
        "| --- | --- | --- | --- | --- | --- |\n"
        "| 2025-01-02 | Deposit A | REF1 | 0.00 | 7000.00 | 17000.00 |\n"
        "| 2025-01-03 | Payment B | REF2 | 2000.00 | 0.00 | 15000.00 |\n"
    )
    resp = client.post(
        "/api/chat/stream",
        data={"prompt": pasted_md, "use_llm": "false"},
    )
    assert resp.status_code == 200
    body_text = resp.text
    assert "PASTED_" in body_text
    assert "DETERMINISTIC_ONLY" in body_text
    assert "7000.00" in body_text
    assert "2000.00" in body_text


def test_southern_coastal_markdown_bold_headers_precedence_and_na_rendering(tmp_path: Path):
    from decimal import Decimal
    from audit.rule_executor import PrecomputationPipeline
    from ingestion.document_ingestion import DocumentIngestionService
    from querying.zero_trust_qa import PlanStep, ZeroTrustQueryPlan, execute_query_plan, render_markdown_from_bundle
    from storage.database import DatabaseManager

    scb_md = """### Southern Coastal Bank — Q2 Statement (Jul 1 – Sep 30, 2026)
- **Account Number:** SCB-4402-8819
- **Currency:** INR
- **Opening Balance:** ₹12,40,000.00
- **Closing Balance:** ₹13,37,800.00

| Date | Description | Reference | Debit | Credit | Balance |
| --- | --- | --- | --- | --- | --- |
| 2026-07-01 | **Opening Balance** | — | — | — | 12,40,000.00 |
| 2026-07-03 | NEFT Grant Inward | UTR-101 | — | 4,50,000.00 | 16,90,000.00 |
| 2026-07-08 | Cloud Hosting 510/101 | INV-201 | 1,15,000.00 | — | 15,75,000.00 |
| 2026-07-12 | Office Rent 510/102 | INV-202 | 84,200.00 | — | 14,90,800.00 |
| 2026-07-18 | Equipment Purchase 510-104 | INV-203 | 2,90,000.00 | — | 12,00,800.00 |
| 2026-07-25 | Fee Collection | DEP-301 | — | 2,95,500.00 | 14,96,300.00 |
| 2026-08-02 | Vendor Payment | POS-901 | 25,000.00 | — | 14,71,300.00 |
| 2026-08-02 | Vendor Payment | POS-901 | 25,000.00 | — | 14,46,300.00 |
| 2026-08-14 | Maintenance 510/105 | INV-204 | 48,500 00 | — | 13,97,800.00 |
| 2026-08-22 | Consulting Fees | INV-205 | 1,50,000.00 | — | 12,47,800.00 |
| 2026-09-05 | Tuition Receipts | DEP-302 | — | 2,50,000.00 | 14,97,800.00 |
| 2026-09-12 | Payroll Disbursement | PAY-401 | 1,20,000.00 | — | 13,77,800.00 |
| 2026-09-25 | Security Services 510-108 | INV-206 | 40,000.00 | — | 13,37,800.00 |
| **Transaction Totals (Jul 1 – Sep 30, 2026)** | | | **8,72,700.00** | **9,95,500.00** | **—** |
"""
    md_file = tmp_path / "southern_coastal_q2.md"
    md_file.write_text(scb_md, encoding="utf-8")

    db = DatabaseManager(tmp_path / "scb.db")
    doc = DocumentIngestionService(db).process_file(md_file, document_id="SCB_Q2")
    assert doc.opening_balance == Decimal("1240000.00")
    assert doc.reported_closing_balance == Decimal("1337800.00")
    assert doc.reported_total_debits == Decimal("872700.00")
    assert doc.reported_total_credits == Decimal("995500.00")

    run, summary, _, findings = PrecomputationPipeline(db).process_document("SCB_Q2")
    by_rule = {f.rule_id: f for f in findings}
    assert by_rule["BAL-001"].status.value == "FAIL"
    assert by_rule["BAL-001"].variance["debits_variance"] == "25000.00"
    assert by_rule["BAL-002"].status.value == "PASS"
    assert by_rule["DUP-001"].status.value == "FAIL"
    assert run.overall_audit_status.value == "FAIL"

    # Verify None summary metric renders as N/A (never 0.00)
    plan = ZeroTrustQueryPlan(
        feasibility="ANSWERABLE",
        steps=[PlanStep(step_id="s_none", op="get_summary_metric", args={"metric_key": "non_contra_income"})],
    )
    bundle = execute_query_plan(plan, doc, summary.model_dump(mode="json"))
    md_out = render_markdown_from_bundle(bundle, [f.model_dump(mode="json") for f in findings], audit_run=run.model_dump(mode="json"), currency="INR")
    assert "| **N/A** |" in md_out
    assert "SUMMARY.non_contra_income = N/A" in md_out
    assert "SUMMARY.non_contra_income = 0.00" not in md_out


def test_southern_coastal_q2_dedup_510_series_and_duplicate_reversal(tmp_path: Path):
    from audit.rule_executor import PrecomputationPipeline
    from ingestion.document_ingestion import DocumentIngestionService
    from querying.zero_trust_qa import (
        PlanStep,
        ZeroTrustQAPipeline,
        ZeroTrustQueryPlan,
        validate_query_plan,
    )
    from storage.database import DatabaseManager

    scb_q2_md = """### Southern Coastal Bank — Q2 Statement (Jul 1 – Sep 30, 2026)
- **Account Number:** SCB-4402-8819
- **Currency:** INR
- **Opening Balance:** ₹12,40,000.00
- **Closing Balance:** ₹13,37,800.00

| Date | Description | Reference | Debit | Credit | Balance |
| --- | --- | --- | --- | --- | --- |
| 2026-07-01 | **Opening Balance** | — | — | — | 12,40,000.00 |
| 2026-07-03 | NEFT Grant Inward | UTR-101 | — | 4,50,000.00 | 16,90,000.00 |
| 2026-07-08 | Cloud Hosting 510/101 | INV-201 | 75,000.00 | — | 16,15,000.00 |
| 2026-07-12 | Office Rent 510/102 | INV-202 | 40,000.00 | — | 15,75,000.00 |
| 2026-07-18 | Software License 510-104 | INV-203 | 48,500 00 | — | 15,26,500.00 |
| 2026-07-25 | Fee Collection | DEP-301 | — | 2,95,500.00 | 18,22,000.00 |
| 2026-08-05 | Payroll Disbursement | PAY-401 | 3,96,700.00 | — | 14,25,300.00 |
| 2026-08-14 | Equipment Lease | INV-204 | 1,50,000.00 | — | 12,75,300.00 |
| 2026-08-22 | Consulting Fees | INV-205 | 1,50,000.00 | — | 11,25,300.00 |
| 2026-09-02 | Telecom Maintenance 510/105 | POS-901 | 18,750.00 | — | 11,06,550.00 |
| 2026-09-02 | Telecom Maintenance 510/105 | POS-901 | 18,750.00 | — | 10,87,800.00 |
| 2026-09-10 | Bank Locker Fee Waiver 510/109 | FEE-000 | 0.00 | — | 10,87,800.00 |
| 2026-09-20 | Tuition Receipts | DEP-302 | — | 2,50,000.00 | 13,37,800.00 |
| **Transaction Totals (Jul 1 – Sep 30, 2026)** | | | **8,72,700.00** | **9,95,500.00** | **—** |
"""
    md_file = tmp_path / "scb_q2_dedup.md"
    md_file.write_text(scb_q2_md, encoding="utf-8")

    db = DatabaseManager(tmp_path / "scb_dedup.db")
    doc = DocumentIngestionService(db).process_file(md_file, document_id="SCB_Q2_DEDUP")
    run, summary, _, findings = PrecomputationPipeline(db).process_document("SCB_Q2_DEDUP")
    assert run.overall_audit_status.value == "FAIL"
    assert str(summary.total_debits) == "897700.00"
    assert str(summary.total_credits) == "995500.00"

    dup_finding = next(f for f in findings if f.rule_id == "DUP-001")
    assert dup_finding.status.value == "FAIL"
    assert dup_finding.calculated_values["excess_duplicate_debits_total"] == "18750.00"
    assert dup_finding.calculated_values["excess_duplicate_row_uids"] == ["DOC_0010"]

    question = (
        "Sum all 510-series debit entries before and after removing the exact duplicate, "
        "calculate their share of total debits before and after deduplication, and reverse the duplicate "
        "to compute the adjusted closing balance."
    )

    # 1. Sanity check rejects a broken plan that adds the full 510-series sum to reported_closing_balance
    bad_plan = ZeroTrustQueryPlan(
        feasibility="ANSWERABLE",
        steps=[
            PlanStep(step_id="s_510", op="select_rows", args={"section": "DEBIT", "account_code_prefix": "510"}),
            PlanStep(step_id="s_510_sum", op="sum_rows", args={"step_ref": "s_510"}),
            PlanStep(step_id="s_cb", op="get_summary_metric", args={"metric_key": "reported_closing_balance"}),
            PlanStep(step_id="s_bad", op="add", args={"left_ref": "s_cb", "right_ref": "s_510_sum"}),
        ],
    )
    bad_errs = validate_query_plan(bad_plan, doc, summary.model_dump(mode="json"), question=question)
    assert any("DUPLICATE_REVERSAL_ERROR" in e for e in bad_errs)

    # 2. Valid deduplication + reversal plan executes cleanly via ZeroTrustQAPipeline
    good_plan_json = json.dumps({
        "feasibility": "ANSWERABLE",
        "missing_evidence": [],
        "false_premise_notes": [],
        "steps": [
            {"step_id": "s_510_gross", "op": "select_rows", "args": {"section": "DEBIT", "account_code_prefix": "510"}},
            {"step_id": "s_510_gross_sum", "op": "sum_rows", "args": {"step_ref": "s_510_gross"}},
            {"step_id": "s_tot_dr", "op": "get_summary_metric", "args": {"metric_key": "total_debits"}},
            {"step_id": "s_510_gross_pct", "op": "ratio_pct", "args": {"numerator_ref": "s_510_gross_sum", "denominator_ref": "s_tot_dr"}},
            {"step_id": "s_510_dedup", "op": "select_rows", "args": {"section": "DEBIT", "account_code_prefix": "510", "exclude_exact_duplicates": True}},
            {"step_id": "s_510_dedup_sum", "op": "sum_rows", "args": {"step_ref": "s_510_dedup"}},
            {"step_id": "s_dup_excess", "op": "select_duplicate_excess_rows", "args": {"direction": "DEBIT"}},
            {"step_id": "s_dup_excess_sum", "op": "sum_rows", "args": {"step_ref": "s_dup_excess"}},
            {"step_id": "s_adj_dr", "op": "subtract", "args": {"left_ref": "s_tot_dr", "right_ref": "s_dup_excess_sum"}},
            {"step_id": "s_510_dedup_pct", "op": "ratio_pct", "args": {"numerator_ref": "s_510_dedup_sum", "denominator_ref": "s_adj_dr"}},
            {"step_id": "s_cb", "op": "get_summary_metric", "args": {"metric_key": "reported_closing_balance"}},
            {"step_id": "s_adj_cb", "op": "add", "args": {"left_ref": "s_cb", "right_ref": "s_dup_excess_sum"}},
        ],
    })

    def _mock_llm(sys_p: str, usr_p: str, schema: Optional[Dict[str, Any]]) -> str:
        if schema is not None:
            return good_plan_json
        return (
            "Gross 510-series debits total {{M1}} ({{M3}} of {{M2}}). "
            "After removing exact duplicate {{M5}}, deduplicated 510-series debits total {{M4}} "
            "({{M7}} of adjusted debits {{M6}}), and the adjusted closing balance is {{M9}}."
        )

    res = ZeroTrustQAPipeline(db=db, llm_callable=_mock_llm).ask("SCB_Q2_DEDUP", question)
    assert res["verifier_status"] == "VERIFIED_PASS", res["verifier_errors"]

    bundle = res["execution_bundle"]
    by_step = {m["step_id"]: m["value"] for m in bundle["metrics"]}
    assert by_step["s_510_gross_sum"] == "201000.00"
    assert by_step["s_510_gross_pct"] == "22.39"
    assert by_step["s_510_dedup_sum"] == "182250.00"
    assert by_step["s_dup_excess_sum"] == "18750.00"
    assert by_step["s_adj_dr"] == "878950.00"
    assert by_step["s_510_dedup_pct"] == "20.73"
    assert by_step["s_adj_cb"] == "1356550.00"

    # Explicit 0.00 row (DOC_0011 Bank Locker Fee Waiver 510/109) MUST be included in matched 510-series rows
    ev_uids = {r["row_uid"] for r in bundle["evidence_rows"]}
    assert "DOC_0011" in ev_uids

    # 3. Verify Stage 2 Sign Guard rejects subtracting a duplicate DEBIT and using gross total_debits for dedup ratio
    wrong_sign_plan = ZeroTrustQueryPlan(
        feasibility="ANSWERABLE",
        steps=[
            PlanStep(step_id="s_510_dedup", op="select_rows", args={"section": "DEBIT", "account_code_prefix": "510", "exclude_exact_duplicates": True}),
            PlanStep(step_id="s_510_dedup_sum", op="sum_rows", args={"step_ref": "s_510_dedup"}),
            PlanStep(step_id="s_gross_dr", op="get_summary_metric", args={"metric_key": "total_debits"}),
            PlanStep(step_id="s_wrong_pct", op="ratio_pct", args={"numerator_ref": "s_510_dedup_sum", "denominator_ref": "s_gross_dr"}),
            PlanStep(step_id="s_cb", op="get_summary_metric", args={"metric_key": "calculated_closing_balance"}),
            PlanStep(step_id="s_dup_dr", op="get_summary_metric", args={"metric_key": "excess_duplicate_debits_total"}),
            PlanStep(step_id="s_wrong_cb", op="subtract", args={"left_ref": "s_cb", "right_ref": "s_dup_dr"}),
        ],
    )
    sign_errs = validate_query_plan(wrong_sign_plan, doc, summary.model_dump(mode="json"), question=question)
    assert any("DUPLICATE_SIGN_ERROR" in e for e in sign_errs)
    assert any("DEDUP_DENOMINATOR_ERROR" in e for e in sign_errs)

    # 4. Verify precomputed adjusted_total_debits & reverse_duplicate_impact give exact M6=20.73 and M8=1356550.00
    precomp_plan = ZeroTrustQueryPlan(
        feasibility="ANSWERABLE",
        steps=[
            PlanStep(step_id="s_510_dedup", op="select_rows", args={"section": "DEBIT", "account_code_prefix": "510", "exclude_exact_duplicates": True}),
            PlanStep(step_id="s_510_dedup_sum", op="sum_rows", args={"step_ref": "s_510_dedup"}),
            PlanStep(step_id="s_adj_dr", op="get_summary_metric", args={"metric_key": "adjusted_total_debits"}),
            PlanStep(step_id="s_m6", op="ratio_pct", args={"numerator_ref": "s_510_dedup_sum", "denominator_ref": "s_adj_dr"}),
            PlanStep(step_id="s_m8", op="reverse_duplicate_impact", args={}),
        ],
    )
    from querying.zero_trust_qa import execute_query_plan
    p_bundle = execute_query_plan(precomp_plan, doc, summary.model_dump(mode="json"))
    p_by_step = {m.step_id: m.value for m in p_bundle.metrics}
    assert p_by_step["s_adj_dr"] == "878950.00"
    assert p_by_step["s_m6"] == "20.73"
    assert p_by_step["s_m8"] == "1356550.00"


def test_duplicate_credit_reversal_subtracts_from_closing_balance(tmp_path: Path):
    from audit.rule_executor import PrecomputationPipeline
    from ingestion.document_ingestion import DocumentIngestionService
    from querying.zero_trust_qa import (
        PlanStep,
        ZeroTrustQueryPlan,
        execute_query_plan,
        validate_query_plan,
    )
    from storage.database import DatabaseManager

    dup_cr_md = """### Credit Reversal Test Bank
- **Account Number:** CR-TEST-01
- **Currency:** INR
- **Opening Balance:** ₹1,00,000.00
- **Closing Balance:** ₹1,50,000.00

| Date | Description | Reference | Debit | Credit | Balance |
| --- | --- | --- | --- | --- | --- |
| 2026-07-01 | Opening Balance | — | — | — | 1,00,000.00 |
| 2026-07-05 | Duplicate Deposit | DEP-777 | — | 25,000.00 | 1,25,000.00 |
| 2026-07-05 | Duplicate Deposit | DEP-777 | — | 25,000.00 | 1,50,000.00 |
"""
    md_file = tmp_path / "dup_credit.md"
    md_file.write_text(dup_cr_md, encoding="utf-8")

    db = DatabaseManager(tmp_path / "dup_cr.db")
    doc = DocumentIngestionService(db).process_file(md_file, document_id="DUP_CR_DOC")
    _, summary, _, _ = PrecomputationPipeline(db).process_document("DUP_CR_DOC")

    # Reversing an excess CREDIT of 25,000.00 must SUBTRACT from 150,000.00 -> 125,000.00
    plan = ZeroTrustQueryPlan(
        feasibility="ANSWERABLE",
        steps=[
            PlanStep(step_id="s_adj_cr", op="get_summary_metric", args={"metric_key": "adjusted_total_credits"}),
            PlanStep(step_id="s_adj_cb", op="get_summary_metric", args={"metric_key": "adjusted_closing_balance_after_duplicate_reversal"}),
            PlanStep(step_id="s_rev", op="reverse_duplicate_impact", args={}),
        ],
    )
    bundle = execute_query_plan(plan, doc, summary.model_dump(mode="json"))
    by_step = {m.step_id: m.value for m in bundle.metrics}
    assert by_step["s_adj_cr"] == "25000.00"
    assert by_step["s_adj_cb"] == "125000.00"
    assert by_step["s_rev"] == "125000.00"

    # Stage 2 Sign Guard rejects ADDING a duplicate CREDIT to closing balance
    bad_cr_plan = ZeroTrustQueryPlan(
        feasibility="ANSWERABLE",
        steps=[
            PlanStep(step_id="s_cb", op="get_summary_metric", args={"metric_key": "calculated_closing_balance"}),
            PlanStep(step_id="s_dup_cr", op="get_summary_metric", args={"metric_key": "excess_duplicate_credits_total"}),
            PlanStep(step_id="s_wrong", op="add", args={"left_ref": "s_cb", "right_ref": "s_dup_cr"}),
        ],
    )
    errs = validate_query_plan(bad_cr_plan, doc, summary.model_dump(mode="json"), question="Reverse the duplicate credit")
    assert any("DUPLICATE_SIGN_ERROR" in e for e in errs)


def test_b2b_tax_invoice_inv_2026_0842_end_to_end(tmp_path: Path):
    from audit.rule_executor import PrecomputationPipeline
    from ingestion.document_ingestion import DocumentIngestionService
    from querying.zero_trust_qa import PlanStep, ZeroTrustQueryPlan, execute_query_plan
    from storage.database import DatabaseManager

    inv_md = """### VERTEX INDUSTRIAL SYSTEMS PVT. LTD. — TAX INVOICE
- **Invoice No:** INV-2026-0842
- **Currency:** INR

| Sl. | HSN/SAC | Description | Qty | Unit Rate (₹) | Amount (₹) |
| --- | --- | --- | --- | --- | --- |
| 1 | 8471 | Industrial PLC Controller Unit | 4 | 32,500.00 | 1,30,000.00 |
| 2 | 8504 | 24V DC Power Supply Module | 10 | 4,800.00 | 48,000.00 |
| 3 | 8537 | Control Panel Enclosure IP65 | 2 | 18,500.00 | 37,000.00 |
| 4 | 9987 | On-Site Calibration Service | 1 | 12,500.00 | 12,500.00 |
| 5 | 9987 | On-Site Calibration Service | 1 | 12,500.00 | 12,500.00 |
| 6 | 8544 | Shielded Control Cable (100m) | 5 | 3,600.00 | 18,000.00 |

| Subtotal | ₹2,68,000.00 |
| GST (18%) | ₹48,240.00 |
| Grand Total | ₹3,16,240.00 |
"""
    md_file = tmp_path / "inv_2026_0842.md"
    md_file.write_text(inv_md, encoding="utf-8")

    db = DatabaseManager(tmp_path / "inv_0842.db")
    doc = DocumentIngestionService(db).process_file(md_file, document_id="INV_2026_0842")
    assert doc.document_profile.value == "INVOICE_OR_LEDGER"
    assert str(doc.reported_subtotal) == "268000.00"
    assert str(doc.tax_rate_pct) == "18"
    assert str(doc.reported_tax_total) == "48240.00"
    assert str(doc.reported_grand_total) == "316240.00"
    assert len(doc.transactions) == 6

    run, summary, _, findings = PrecomputationPipeline(db).process_document("INV_2026_0842")
    by_rule = {f.rule_id: f for f in findings}
    assert by_rule["QUAL-001"].status.value == "PASS", by_rule["QUAL-001"].evidence_refs
    assert by_rule["INV-001"].status.value == "PASS"
    assert by_rule["BAL-001"].status.value == "FAIL"
    assert by_rule["BAL-001"].calculated_values["calc_subtotal"] == "258000.00"
    assert by_rule["BAL-001"].variance["subtotal_variance"] == "-10000.00"
    assert by_rule["BAL-001"].calculated_values["calc_tax"] == "46440.00"
    assert by_rule["BAL-001"].calculated_values["calc_grand_total"] == "304440.00"
    assert by_rule["DUP-001"].status.value == "FAIL"
    assert by_rule["DUP-001"].calculated_values["exact_duplicate_groups"] == 1
    assert by_rule["DUP-001"].calculated_values["excess_duplicate_debits_total"] == "12500.00"
    assert by_rule["BAL-002"].status.value == "NOT_APPLICABLE"
    assert run.overall_audit_status.value == "FAIL"

    # Verify deduplicated invoice summary fields + Hardware (HSN 84xx/85xx) shares
    plan = ZeroTrustQueryPlan(
        feasibility="ANSWERABLE",
        steps=[
            PlanStep(step_id="s_hw", op="select_rows", args={"account_code_prefixes": ["84", "85"]}),
            PlanStep(step_id="s_hw_sum", op="sum_rows", args={"step_ref": "s_hw"}),
            PlanStep(step_id="s_calc_sub", op="get_summary_metric", args={"metric_key": "calc_subtotal"}),
            PlanStep(step_id="s_hw_gross_pct", op="ratio_pct", args={"numerator_ref": "s_hw_sum", "denominator_ref": "s_calc_sub"}),
            PlanStep(step_id="s_adj_sub", op="get_summary_metric", args={"metric_key": "adjusted_subtotal"}),
            PlanStep(step_id="s_hw_adj_pct", op="ratio_pct", args={"numerator_ref": "s_hw_sum", "denominator_ref": "s_adj_sub"}),
            PlanStep(step_id="s_adj_tax", op="get_summary_metric", args={"metric_key": "adjusted_tax"}),
            PlanStep(step_id="s_adj_gt", op="get_summary_metric", args={"metric_key": "adjusted_grand_total"}),
            PlanStep(step_id="s_overbill", op="get_summary_metric", args={"metric_key": "total_overbilling"}),
        ],
    )
    bundle = execute_query_plan(plan, doc, summary.model_dump(mode="json"))
    by_step = {m.step_id: m.value for m in bundle.metrics}
    assert by_step["s_hw_sum"] == "233000.00"
    assert by_step["s_hw_gross_pct"] == "90.31"
    assert by_step["s_adj_sub"] == "245500.00"
    assert by_step["s_hw_adj_pct"] == "94.91"
    assert by_step["s_adj_tax"] == "44190.00"
    assert by_step["s_adj_gt"] == "289690.00"
    assert by_step["s_overbill"] == "26550.00"





