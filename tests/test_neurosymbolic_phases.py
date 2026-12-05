"""Tests for Phases 1-4: Typed Claims Gate, Stage 0.5 Policy & FinancialQuantity, Minor-Unit SQL + PAL Sandbox, OpenCV & HITL Approval."""

from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.server import create_app
from audit.rule_executor import PrecomputationPipeline
from extraction.image_preprocessor import preprocess_image_cv2
from ingestion.document_ingestion import DocumentIngestionService
from querying.policy_and_units import (
    FinancialQuantity,
    UnitMismatchError,
    extract_policy_context_deterministic,
)
from querying.symbolic_sandbox import (
    SandboxSecurityError,
    execute_pal_code,
    execute_readonly_sql,
    minor_to_decimal,
    validate_pal_ast,
)
from querying.zero_trust_qa import (
    AuditClaim,
    AuditClaimsResponse,
    PlanStep,
    ZeroTrustQAPipeline,
    ZeroTrustQueryPlan,
    execute_query_plan,
    validate_audit_claims,
    validate_query_plan,
    verify_generated_prose,
)
from schemas.document import ProcessingStatus
from storage.database import DatabaseManager
from storage.document_repository import DocumentRepository
from storage.financial_repository import FinancialRepository


def test_phase1_typed_metrics_audit_claim_gate_and_semantic_unit_guard(tmp_path: Path):
    db = DatabaseManager(tmp_path / "p1.db")
    payload = {
        "document_id": "P1_DOC",
        "document_type": "invoice_or_ledger",
        "currency": "EUR",
        "transactions": [
            {"transaction_id": "R1", "section": "SCHEDULE", "description": "Item 1", "debit": "100.00", "credit": "0.00", "amount": "100.00"},
            {"transaction_id": "R2", "section": "SCHEDULE", "description": "Item 2", "debit": "200.00", "credit": "0.00", "amount": "200.00"},
        ],
    }
    DocumentIngestionService(db).ingest_dict(payload)
    PrecomputationPipeline(db).process_document("P1_DOC")
    doc = DocumentRepository(db).get_document("P1_DOC")
    summary = FinancialRepository(db).get_current_summary("P1_DOC")

    plan = ZeroTrustQueryPlan(
        feasibility="ANSWERABLE",
        steps=[
            PlanStep(step_id="s_all", op="select_rows", args={"section": "SCHEDULE"}),
            PlanStep(step_id="s_cnt", op="count_rows", args={"step_ref": "s_all"}),
            PlanStep(step_id="s_miss", op="get_summary_metric", args={"metric_key": "missing_amount_transaction_count"}),
            PlanStep(step_id="s_diff", op="subtract", args={"left_ref": "s_miss", "right_ref": "s_cnt"}),
        ],
    )
    bundle = execute_query_plan(plan, doc, summary)
    m_diff = next(m for m in bundle.metrics if m.step_id == "s_diff")
    assert m_diff.semantic_kind == "COUNT_DELTA"
    assert m_diff.value == "-2"

    # 1. Semantic Compatibility Gate rejects binding COUNT_DELTA to FOOTING_VARIANCE
    bad_claims = AuditClaimsResponse(
        claims=[
            AuditClaim(
                metric_token=m_diff.token,
                claim_category="FOOTING_VARIANCE",
                statement="There is a footing discrepancy of -2.",
            )
        ]
    )
    claim_errs = validate_audit_claims(bad_claims, bundle, doc, summary)
    assert any("SEMANTIC_CLAIM_MISMATCH" in e for e in claim_errs)

    # 2. Semantic Unit-Phrase Guard rejects describing COUNT_DELTA as currency/footing discrepancy in prose
    prose_errs = verify_generated_prose(
        "The audit identified a discrepancy of -2 million EUR.",
        bundle,
        doc,
        summary,
    )
    assert any("SEMANTIC_UNIT_MISMATCH" in e for e in prose_errs)

    # 3. Valid structured AuditClaimsResponse passes cleanly
    good_claims = AuditClaimsResponse(
        claims=[
            AuditClaim(
                metric_token="M1",
                claim_category="ROW_COUNT",
                statement="There are 2 line items in the schedule.",
            ),
            AuditClaim(
                metric_token=m_diff.token,
                claim_category="COUNT_DELTA",
                statement="Missing rows minus total rows equals -2.",
            ),
        ],
        conclusion="Row counts verified.",
    )
    assert validate_audit_claims(good_claims, bundle, doc, summary) == []


def test_phase2_financial_quantity_and_stage05_policy_context():
    q_thous = FinancialQuantity(value=Decimal("250.09"), currency="USD", scale_exp=3, kind="CURRENCY")
    q_raw = FinancialQuantity(value=Decimal("1000.00"), currency="USD", scale_exp=0, kind="CURRENCY")
    added = q_thous.add(q_raw)
    assert added.scale_exp == 0
    assert added.value == Decimal("251090.00")

    with pytest.raises(UnitMismatchError):
        q_thous.add(FinancialQuantity(value=Decimal("100.00"), currency="EUR", scale_exp=0, kind="CURRENCY"))
    with pytest.raises(UnitMismatchError):
        q_thous.add(FinancialQuantity(value=Decimal("5"), currency="NONE", scale_exp=0, kind="COUNT"))

    ctx = extract_policy_context_deterministic(
        "Sanction terms ($ in thousands): 15% uniform margin/haircut; debtors aged > 90 days excluded; Sanctioned limit = 250.09; Drawn balance = 311.23.",
        default_currency="USD",
    )
    p = ctx.to_params_dict()
    assert p["margin_pct"] == Decimal("15")
    assert p["max_debtor_age_days"] == Decimal("90")
    assert p["sanctioned_limit"] == Decimal("250.09")
    assert p["drawn_balance"] == Decimal("311.23")
    assert ctx.to_quantities_dict()["sanctioned_limit"].scale_exp == 3

    aml_ctx = extract_policy_context_deterministic(
        "Review against CTR threshold (INR 10,00,000.00) with rolling 7-day window.",
        default_currency="INR",
    )
    assert aml_ctx.to_params_dict()["ctr_threshold"] == Decimal("1000000.00")
    assert aml_ctx.to_params_dict()["rolling_window_days"] == Decimal("7")


def test_phase3_readonly_minor_unit_sql_and_pal_sandbox(tmp_path: Path):
    db = DatabaseManager(tmp_path / "p3.db")
    payload = {
        "document_id": "AML_DOC",
        "document_type": "bank_statement",
        "currency": "INR",
        "transactions": [
            {"transaction_id": "T1", "date": "2026-11-01", "description": "Cash Dep", "debit": "0.00", "credit": "490000.00"},
            {"transaction_id": "T2", "date": "2026-11-03", "description": "Cash Dep", "debit": "0.00", "credit": "495000.00"},
            {"transaction_id": "T3", "date": "2026-11-05", "description": "Cash Dep", "debit": "0.00", "credit": "480000.00"},
            {"transaction_id": "T4", "date": "2026-11-25", "description": "Cash Dep", "debit": "0.00", "credit": "200000.00"},
        ],
    }
    DocumentIngestionService(db).ingest_dict(payload)
    PrecomputationPipeline(db).process_document("AML_DOC")

    # 1. Read-only rolling 7-day window over integer minor units & txn_epoch_day
    sql = """
        SELECT MAX(win_minor) AS max_7d_minor
        FROM (
            SELECT SUM(credit_minor) OVER (
                ORDER BY txn_epoch_day
                RANGE BETWEEN 6 PRECEDING AND CURRENT ROW
            ) AS win_minor
            FROM transactions
            WHERE document_id = 'AML_DOC'
        )
    """
    rows = execute_readonly_sql(db.db_path, sql)
    assert minor_to_decimal(rows[0]["max_7d_minor"], "INR") == Decimal("1465000.00")

    # 2. SQL sandbox blocks mutations & schema tables
    with pytest.raises(SandboxSecurityError):
        execute_readonly_sql(db.db_path, "DELETE FROM transactions")
    with pytest.raises(SandboxSecurityError):
        execute_readonly_sql(db.db_path, "SELECT * FROM sqlite_master")

    # 3. PAL sandbox blocks imports, floats, and dunders
    with pytest.raises(SandboxSecurityError):
        validate_pal_ast("import os\nresult = Decimal('1')")
    with pytest.raises(SandboxSecurityError):
        validate_pal_ast("result = 0.15 * 100")
    with pytest.raises(SandboxSecurityError):
        validate_pal_ast("result = ROWS.__class__")

    # 4. End-to-end PAL + Policy execution inside ZeroTrustQueryPlan (Drawing Power)
    doc = DocumentRepository(db).get_document("AML_DOC")
    summary = FinancialRepository(db).get_current_summary("AML_DOC")
    policy_ctx = extract_policy_context_deterministic(
        "15% uniform margin; sanctioned limit = 1000000.00",
        default_currency="INR",
    )
    pal_code = (
        "eligible = sum((r['amount'] for r in ROWS if r['amount']), Decimal('0.00'))\n"
        "after_margin = eligible * (Decimal('1') - PARAMS['margin_pct'] / Decimal('100'))\n"
        "result = min(after_margin, PARAMS['sanctioned_limit'])"
    )
    pal_plan = ZeroTrustQueryPlan(
        feasibility="ANSWERABLE",
        steps=[
            PlanStep(step_id="s_rows", op="select_rows", args={}),
            PlanStep(step_id="s_dp", op="pal_compute", args={"step_ref": "s_rows", "code": pal_code, "label": "Effective DP"}),
        ],
    )
    assert validate_query_plan(pal_plan, doc, summary) == []
    bundle = execute_query_plan(pal_plan, doc, summary, db_path=db.db_path, policy_ctx=policy_ctx)
    assert bundle.metrics[0].value == "1000000.00"
    assert bundle.metrics[0].semantic_kind == "POLICY_COMPUTED"
    assert len(bundle.policy_parameters) == 2


def test_phase4_opencv_preprocessing_stp_quarantine_and_hitl_approval(tmp_path: Path):
    from PIL import Image, ImageDraw

    # 1. OpenCV preprocessor produces clean temp PNG on a skewed synthetic image
    img_path = tmp_path / "skewed_test.png"
    im = Image.new("RGB", (600, 400), color=(245, 245, 245))
    draw = ImageDraw.Draw(im)
    draw.rectangle([40, 40, 560, 360], outline=(30, 30, 30), width=3)
    draw.text((80, 120), "EU OV1 5.270.934,81", fill=(10, 10, 10))
    im_rot = im.rotate(3.0, expand=True, fillcolor=(245, 245, 245))
    im_rot.save(img_path)

    prep_path, is_tmp = preprocess_image_cv2(img_path)
    try:
        assert is_tmp is True
        assert prep_path.exists()
        with Image.open(prep_path) as out_im:
            assert out_im.size[0] >= 1400
    finally:
        if is_tmp and prep_path.exists():
            prep_path.unlink()

    # 2. Quarantine + HITL inline approval flow via FastAPI endpoints
    app = create_app(db_path=tmp_path / "hitl.db", llama_url="http://127.0.0.1:19999")
    client = TestClient(app)

    bad_doc = {
        "document_id": "HITL_DOC",
        "document_type": "invoice_or_ledger",
        "currency": "EUR",
        "transactions": [
            {"transaction_id": "SCH_1", "row_uid": "SCH_1", "section": "SCHEDULE", "description": "Line 1", "raw_amount_text": "bad_ocr"},
            {"transaction_id": "SCH_2", "row_uid": "SCH_2", "section": "SCHEDULE", "description": "Line 2", "amount": None, "is_blank_amount": True},
            {"transaction_id": "SCH_3", "row_uid": "SCH_3", "section": "SCHEDULE", "description": "Line 3", "amount": None, "is_blank_amount": True},
        ],
    }
    up = client.post(
        "/api/pipeline/upload",
        files={"file": ("bad_eu.json", json.dumps(bad_doc).encode("utf-8"), "application/json")},
        data={"document_id": "HITL_DOC", "use_vision_ocr": "false"},
    )
    assert up.status_code == 200
    assert up.json()["document"]["processing_status"] == ProcessingStatus.AWAITING_HUMAN_REVIEW.value

    # Q&A is blocked while AWAITING_HUMAN_REVIEW / EXTRACTION_INVALID
    q_blocked = client.post("/api/query", json={"document_id": "HITL_DOC", "question": "What is the sum?", "use_llm": False})
    assert q_blocked.status_code == 200
    assert q_blocked.json()["verification_status"] == "NOT_IN_EVIDENCE"

    # Fetch review payload, submit corrected European-format amounts, and verify unlock
    rev = client.get("/api/documents/HITL_DOC/review")
    assert rev.status_code == 200
    assert rev.json()["processing_status"] == "AWAITING_HUMAN_REVIEW"

    ap = client.post(
        "/api/documents/HITL_DOC/approve-extraction",
        json={
            "currency": "EUR",
            "transactions": [
                {"row_uid": "SCH_1", "amount": "5.270.934,81", "is_blank_amount": False},
                {"row_uid": "SCH_2", "amount": "1.000.000,00", "is_blank_amount": False},
                {"row_uid": "SCH_3", "amount": None, "is_blank_amount": True},
            ],
        },
    )
    assert ap.status_code == 200, ap.text
    ap_data = ap.json()
    assert ap_data["document"]["processing_status"] == "PROCESSED"
    assert ap_data["document"]["version"] == 2
    assert ap_data["financial_summary"]["total_debits"] == "6270934.81"

    q_ok = client.post("/api/query", json={"document_id": "HITL_DOC", "question": "What is the total?", "use_llm": False})
    assert q_ok.status_code == 200
    assert "6270934.81" in q_ok.json()["grounded_answer"]["answer"]
