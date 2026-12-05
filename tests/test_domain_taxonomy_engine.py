"""Tests for all 7-Domain Banking Audit calculators, taxonomy router, and FastAPI endpoints."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from app.server import create_app
from domain_audit.calculators import (
    analyze_alm_buckets,
    analyze_nostro_aging,
    check_reg_e_timelines,
    check_sod_conflicts,
    compute_accrued_interest,
    compute_basel_cet1,
    compute_drawing_power,
    compute_dscr_and_covenant,
    compute_moc_reversal,
    compute_ndtl_crr_slr,
    compute_rbi_irac_npa,
    detect_structuring_smurfing,
)
from domain_audit.taxonomy_router import TAXONOMY_CATALOG, BankingAuditTaxonomyEngine
from integrations.llama_server_client import LlamaServerClient
from storage.database import DatabaseManager


def test_credit_risk_calculators():
    # RBI IRAC 95 DPD with day 88 restructuring & 0.4% provision
    irac = compute_rbi_irac_npa(dpd=95, outstanding_principal="10000000.00", current_provision_pct="0.40", restructuring_day=88)
    assert irac["is_npa"] is True
    assert irac["asset_classification"] == "SUB_STANDARD"
    assert irac["required_minimum_provision_pct"] == "15.00"
    assert irac["minimum_provision_shortfall_pct"] == "14.60"
    assert irac["provisioning_shortfall_amount"] == "1460000.00"

    # DSCR Covenant Check
    dscr = compute_dscr_and_covenant(net_operating_income="1120000.00", total_debt_service="1000000.00", required_dscr="1.25")
    assert dscr["actual_dscr"] == "1.1200"
    assert dscr["technical_default"] is True

    # Collateral & Drawing Power ($2M stock, $1.2M insurance cap, 25% margin)
    dp = compute_drawing_power(claimed_inventory="2000000.00", insurance_cap="1200000.00", margin_pct="25", current_drawn="1050000.00")
    assert dp["eligible_drawing_power"] == "900000.00"
    assert dp["over_financing_exposure"] == "150000.00"


def test_accounting_capital_aml_controls_statutory_calculators():
    # Nostro > 60 days
    nostro = analyze_nostro_aging([
        {"item_id": "N1", "age_days": 95, "amount": "45000.00"},
        {"item_id": "N2", "age_days": 25, "amount": "8000.00"},
    ], threshold_days=60)
    assert nostro["flagged_count"] == 1
    assert nostro["total_flagged_amount"] == "45000.00"

    # SOFR + 250 bps with 5.0% floor
    acc = compute_accrued_interest(principal="10000000.00", base_rate_pct="2.25", spread_bps="250", floor_pct="5.00", days=90, day_count=360, billed_interest="118500.00")
    assert acc["effective_rate_pct"] == "5.0000"
    assert acc["expected_accrued_interest"] == "125000.00"
    assert acc["finding_type"] == "REVENUE_LEAKAGE"

    # Basel III CET1
    cet1 = compute_basel_cet1(cet1_capital="120000000.00", exposures=[
        {"name": "AAA Corp", "amount": "500000000.00", "applied_weight_pct": "20", "basel_weight_pct": "20"},
        {"name": "Unrated Corp", "amount": "400000000.00", "applied_weight_pct": "50", "basel_weight_pct": "100"},
    ])
    assert cet1["recomputed_rwa"] == "500000000.00"
    assert cet1["recalculated_cet1_ratio_pct"] == "24.00"
    assert len(cet1["weight_mismatches"]) == 1

    # NDTL / CRR / SLR
    ndtl = compute_ndtl_crr_slr("400.00", "600.00", "50.00", actual_crr_cash="45.00", actual_slr_assets="185.00")
    assert ndtl["recalculated_ndtl"] == "1050.00"
    assert ndtl["crr_shortfall"] == "2.25"
    assert ndtl["slr_shortfall"] == "4.00"

    # ALM Buckets
    alm = analyze_alm_buckets([
        {"bucket": "1d", "inflows": "80", "outflows": "110"},
        {"bucket": "2-7d", "inflows": "90", "outflows": "140"},
    ], tolerance_limit_pct="-20.00")
    assert "2-7d" in alm["breached_buckets"]

    # AML Structuring ($9,800 x 4)
    aml = detect_structuring_smurfing([
        {"date": "2026-11-03", "branch": "B1", "amount": "9800.00"},
        {"date": "2026-11-10", "branch": "B2", "amount": "9800.00"},
        {"date": "2026-11-17", "branch": "B3", "amount": "9800.00"},
    ])
    assert aml["sar_str_escalation_recommended"] is True

    # SoD Matrix
    sod = check_sod_conflicts([{"user": "J. Rao", "permissions": ["Create Vendor/Beneficiary", "Approve Payment"]}])
    assert sod["conflict_count"] == 1

    # US Reg E Timelines (Oct 1 -> Oct 22 > 10 bdays, Oct 1 -> Dec 5 = 65 cdays > 45 cdays)
    rege = check_reg_e_timelines("2026-10-01", "2026-10-22", "2026-12-05")
    assert rege["provisional_credit_violation"] is True
    assert rege["final_resolution_violation"] is True

    # India MOC
    moc = compute_moc_reversal("1450000.00", account_count=12)
    assert moc["reversal_amount"] == "1450000.00"


def test_taxonomy_engine_and_api_endpoints(tmp_path: Path):
    db = DatabaseManager(tmp_path / "test_tax.db")
    offline_client = LlamaServerClient(base_url="http://127.0.0.1:19999")
    engine = BankingAuditTaxonomyEngine(db=db, llama_client=offline_client)

    res = engine.analyze(
        question="Based on RBI IRAC norms, is this account an NPA and what is the minimum provisioning shortfall?",
        context_text="Loan ledger showing 95 days past due (DPD) and current provision held at 0.4%.",
        use_llm=False,
    )
    assert res["sub_domain"]["id"] == "npa_provisioning"
    assert res["deterministic_calculation"]["is_npa"] is True
    assert res["deterministic_calculation"]["minimum_provision_shortfall_pct"] == "14.60"

    app = create_app(db_path=tmp_path / "test_tax_api.db", llama_url="http://127.0.0.1:19999")
    client = TestClient(app)
    r_cat = client.get("/api/taxonomy/catalog")
    assert r_cat.status_code == 200
    assert len(r_cat.json()["domains"]) == len(TAXONOMY_CATALOG) == 7

    r_an = client.post(
        "/api/taxonomy/analyze",
        json={
            "question": "Compute eligible Drawing Power",
            "context_text": "Stock statement claiming $2,000,000 in inventory, insurance policy capped at $1,200,000, 25% margin.",
            "use_llm": False,
        },
    )
    assert r_an.status_code == 200
    assert r_an.json()["deterministic_calculation"]["eligible_drawing_power"] == "900000.00"
