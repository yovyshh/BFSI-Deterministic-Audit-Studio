"""
Deterministic Decimal Calculators for the 7-Domain Banking Audit Taxonomy (US, EU & India).

All monetary, ratio, and regulatory threshold calculations use Python `Decimal`
(never binary `float`) so figures are exact, reproducible, and audit-grade.
"""

from __future__ import annotations

import re
from datetime import datetime, timedelta
from decimal import Decimal, ROUND_HALF_UP
from typing import Any, Dict, List, Optional, Sequence, Tuple

from schemas.money import parse_decimal_strict

Q2 = Decimal("0.01")
Q4 = Decimal("0.0001")
HUNDRED = Decimal("100")
_CURRENCY_STRIP_RE = re.compile(r"(?:rs\.?|inr|usd|eur|gbp|aed|sgd|jpy|[₹$€£%,\s])", flags=re.IGNORECASE)


def _d(val: Any, name: str = "value") -> Decimal:
    if isinstance(val, str):
        cleaned = _CURRENCY_STRIP_RE.sub("", val.strip())
        return parse_decimal_strict(cleaned, name)
    return parse_decimal_strict(val, name)


def _q2(val: Decimal) -> str:
    return str(val.quantize(Q2, rounding=ROUND_HALF_UP))


def _q4(val: Decimal) -> str:
    return str(val.quantize(Q4, rounding=ROUND_HALF_UP))


# ---------------------------------------------------------------------------
# 1. Credit Risk & Loan Portfolio Auditing
# ---------------------------------------------------------------------------

def compute_rbi_irac_npa(
    dpd: int,
    outstanding_principal: Any = "100.00",
    current_provision_pct: Any = "0.40",
    restructuring_day: Optional[int] = None,
    secured: bool = True,
    months_in_npa: int = 0,
    is_loss_asset: bool = False,
) -> Dict[str, Any]:
    """
    RBI IRAC Asset Classification & Minimum Provisioning Shortfall.
    - DPD > 90 -> NPA (Sub-standard if <= 12 months in NPA; Doubtful if > 12m; Loss if uncollectible).
    - Minimum Sub-standard provision: 15% (secured) / 25% (unsecured).
    - Pending restructuring request on day 88 does NOT defer NPA classification once DPD > 90.
    """
    principal = _d(outstanding_principal, "outstanding_principal")
    held_pct = _d(current_provision_pct, "current_provision_pct")
    held_amt = (principal * held_pct / HUNDRED).quantize(Q2, rounding=ROUND_HALF_UP)

    if is_loss_asset:
        classification = "LOSS"
        req_pct = Decimal("100.00")
    elif dpd > 90:
        if months_in_npa > 36:
            classification = "DOUBTFUL_3"
            req_pct = Decimal("100.00")
        elif months_in_npa > 12:
            classification = "DOUBTFUL_1_2"
            req_pct = Decimal("25.00") if secured else Decimal("100.00")
        else:
            classification = "SUB_STANDARD"
            req_pct = Decimal("15.00") if secured else Decimal("25.00")
    else:
        classification = "STANDARD"
        req_pct = Decimal("0.40")

    req_amt = (principal * req_pct / HUNDRED).quantize(Q2, rounding=ROUND_HALF_UP)
    shortfall_pct = max(Decimal("0.00"), req_pct - held_pct)
    shortfall_amt = max(Decimal("0.00"), req_amt - held_amt)

    notes: List[str] = []
    if dpd > 90 and restructuring_day is not None:
        notes.append(
            f"Restructuring request dated day {restructuring_day} does not prevent NPA downgrade once DPD ({dpd}) > 90 without implemented resolution."
        )

    return {
        "framework": "RBI_IRAC",
        "dpd": dpd,
        "is_npa": dpd > 90 or is_loss_asset,
        "asset_classification": classification,
        "secured": secured,
        "outstanding_principal": _q2(principal),
        "current_provision_pct": _q2(held_pct),
        "required_minimum_provision_pct": _q2(req_pct),
        "minimum_provision_shortfall_pct": _q2(shortfall_pct),
        "current_provision_amount": _q2(held_amt),
        "required_provision_amount": _q2(req_amt),
        "provisioning_shortfall_amount": _q2(shortfall_amt),
        "status": "FAIL" if shortfall_amt > Decimal("0.00") or dpd > 90 else "PASS",
        "notes": notes,
    }


def compute_dscr_and_covenant(
    net_operating_income: Any,
    total_debt_service: Any,
    required_dscr: Any = "1.25",
    clause_ref: str = "Clause 4.2",
) -> Dict[str, Any]:
    """Compute Debt Service Coverage Ratio (DSCR) and check technical default against covenant."""
    noi = _d(net_operating_income, "net_operating_income")
    tds = _d(total_debt_service, "total_debt_service")
    req = _d(required_dscr, "required_dscr")
    if tds <= Decimal("0.00"):
        raise ValueError("total_debt_service must be greater than zero.")

    dscr = (noi / tds).quantize(Q4, rounding=ROUND_HALF_UP)
    breached = dscr < req
    variance = (dscr - req).quantize(Q4, rounding=ROUND_HALF_UP)

    return {
        "net_operating_income": _q2(noi),
        "total_debt_service": _q2(tds),
        "actual_dscr": _q4(dscr),
        "required_dscr": _q4(req),
        "covenant_variance": _q4(variance),
        "technical_default": breached,
        "clause_ref": clause_ref,
        "status": "FAIL" if breached else "PASS",
    }


def compute_drawing_power(
    claimed_inventory: Any,
    insurance_cap: Any,
    margin_pct: Any = "25",
    current_drawn: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Compute Working Capital Drawing Power (DP):
      eligible_stock = min(claimed_inventory, insurance_cap)
      drawing_power  = eligible_stock * (1 - margin_pct / 100)
    """
    inv = _d(claimed_inventory, "claimed_inventory")
    ins = _d(insurance_cap, "insurance_cap")
    margin = _d(margin_pct, "margin_pct")

    eligible_stock = min(inv, ins)
    uncovered_stock = max(Decimal("0.00"), inv - ins)
    dp = (eligible_stock * (HUNDRED - margin) / HUNDRED).quantize(Q2, rounding=ROUND_HALF_UP)

    drawn_val: Optional[Decimal] = _d(current_drawn, "current_drawn") if current_drawn is not None else None
    over_financing = max(Decimal("0.00"), drawn_val - dp) if drawn_val is not None else None

    return {
        "claimed_inventory": _q2(inv),
        "insurance_cap": _q2(ins),
        "eligible_insured_stock": _q2(eligible_stock),
        "uninsured_stock_excluded": _q2(uncovered_stock),
        "margin_pct": _q2(margin),
        "eligible_drawing_power": _q2(dp),
        "current_drawn": _q2(drawn_val) if drawn_val is not None else None,
        "over_financing_exposure": _q2(over_financing) if over_financing is not None else None,
        "status": "FAIL" if (over_financing is not None and over_financing > Decimal("0.00")) or uncovered_stock > Decimal("0.00") else "PASS",
    }


# ---------------------------------------------------------------------------
# 2. Financial Accounting, GL Reconciliation & Treasury
# ---------------------------------------------------------------------------

def analyze_nostro_aging(
    items: Sequence[Dict[str, Any]],
    threshold_days: int = 60,
) -> Dict[str, Any]:
    """Identify Nostro/Vostro or suspense open items aged beyond `threshold_days`."""
    flagged: List[Dict[str, Any]] = []
    total_flagged = Decimal("0.00")
    total_all = Decimal("0.00")

    for idx, it in enumerate(items, start=1):
        amt = _d(it.get("amount", "0.00"), f"item[{idx}].amount")
        age = int(it.get("age_days", 0))
        total_all += abs(amt)
        if age > threshold_days:
            total_flagged += abs(amt)
            flagged.append({
                "item_id": it.get("item_id") or f"ITEM_{idx}",
                "age_days": age,
                "amount": _q2(amt),
                "description": it.get("description", ""),
            })

    return {
        "threshold_days": threshold_days,
        "total_items": len(items),
        "flagged_count": len(flagged),
        "flagged_items": flagged,
        "total_flagged_amount": _q2(total_flagged),
        "total_open_amount": _q2(total_all),
        "status": "FAIL" if flagged else "PASS",
    }


def compute_accrued_interest(
    principal: Any,
    base_rate_pct: Any,
    spread_bps: Any = "0",
    floor_pct: Any = "0",
    days: int = 90,
    day_count: int = 360,
    billed_interest: Optional[Any] = None,
) -> Dict[str, Any]:
    """Recompute accrued interest with index + spread + floor and detect leakage/overcharge."""
    p = _d(principal, "principal")
    base = _d(base_rate_pct, "base_rate_pct")
    spread_pct = _d(spread_bps, "spread_bps") / HUNDRED
    floor = _d(floor_pct, "floor_pct")

    contractual_rate = base + spread_pct
    effective_rate = max(contractual_rate, floor)
    accrued = (p * (effective_rate / HUNDRED) * Decimal(days) / Decimal(day_count)).quantize(
        Q2, rounding=ROUND_HALF_UP
    )

    billed_d = _d(billed_interest, "billed_interest") if billed_interest is not None else None
    variance = (billed_d - accrued).quantize(Q2, rounding=ROUND_HALF_UP) if billed_d is not None else None
    classification = None
    if variance is not None:
        if variance > Decimal("0.00"):
            classification = "OVERCHARGE"
        elif variance < Decimal("0.00"):
            classification = "REVENUE_LEAKAGE"
        else:
            classification = "EXACT_MATCH"

    return {
        "principal": _q2(p),
        "base_rate_pct": _q4(base),
        "spread_bps": str(spread_bps),
        "floor_pct": _q4(floor),
        "effective_rate_pct": _q4(effective_rate),
        "days": days,
        "day_count": day_count,
        "expected_accrued_interest": _q2(accrued),
        "billed_interest": _q2(billed_d) if billed_d is not None else None,
        "variance": _q2(variance) if variance is not None else None,
        "finding_type": classification,
        "status": "FAIL" if variance is not None and variance != Decimal("0.00") else "PASS",
    }


# ---------------------------------------------------------------------------
# 3. Capital Adequacy, Liquidity & Risk Analytics
# ---------------------------------------------------------------------------

def compute_basel_cet1(
    cet1_capital: Any,
    exposures: Sequence[Dict[str, Any]],
    minimum_cet1_pct: Any = "4.50",
) -> Dict[str, Any]:
    """
    Recalculate Basel III Risk-Weighted Assets (RWA) and CET1 ratio.
    Each exposure dict: {name, amount, applied_weight_pct, basel_weight_pct}.
    """
    cet1 = _d(cet1_capital, "cet1_capital")
    min_req = _d(minimum_cet1_pct, "minimum_cet1_pct")
    reported_rwa = Decimal("0.00")
    recomputed_rwa = Decimal("0.00")
    weight_mismatches: List[Dict[str, Any]] = []

    for exp in exposures:
        amt = _d(exp.get("amount", "0.00"), "exposure.amount")
        app_w = _d(exp.get("applied_weight_pct", "100"), "applied_weight_pct")
        basel_w = _d(exp.get("basel_weight_pct", app_w), "basel_weight_pct")
        reported_rwa += amt * app_w / HUNDRED
        recomputed_rwa += amt * basel_w / HUNDRED
        if app_w != basel_w:
            weight_mismatches.append({
                "exposure": exp.get("name", "Exposure"),
                "amount": _q2(amt),
                "applied_weight_pct": _q2(app_w),
                "basel_weight_pct": _q2(basel_w),
            })

    reported_rwa = reported_rwa.quantize(Q2, rounding=ROUND_HALF_UP)
    recomputed_rwa = recomputed_rwa.quantize(Q2, rounding=ROUND_HALF_UP)
    cet1_ratio = ((cet1 / recomputed_rwa) * HUNDRED).quantize(Q2, rounding=ROUND_HALF_UP) if recomputed_rwa > 0 else Decimal("0.00")
    breach = cet1_ratio < min_req

    return {
        "cet1_capital": _q2(cet1),
        "reported_rwa": _q2(reported_rwa),
        "recomputed_rwa": _q2(recomputed_rwa),
        "rwa_variance": _q2(recomputed_rwa - reported_rwa),
        "recalculated_cet1_ratio_pct": _q2(cet1_ratio),
        "minimum_cet1_pct": _q2(min_req),
        "weight_mismatches": weight_mismatches,
        "status": "FAIL" if breach or weight_mismatches else "PASS",
    }


def compute_ndtl_crr_slr(
    demand_liabilities: Any,
    time_liabilities: Any,
    improperly_excluded_interbank: Any = "0.00",
    actual_crr_cash: Any = "0.00",
    actual_slr_assets: Any = "0.00",
    crr_pct: Any = "4.50",
    slr_pct: Any = "18.00",
) -> Dict[str, Any]:
    """Recalculate India NDTL and check CRR / SLR reserve maintenance compliance."""
    dl = _d(demand_liabilities, "demand_liabilities")
    tl = _d(time_liabilities, "time_liabilities")
    excl = _d(improperly_excluded_interbank, "improperly_excluded_interbank")
    crr_held = _d(actual_crr_cash, "actual_crr_cash")
    slr_held = _d(actual_slr_assets, "actual_slr_assets")

    ndtl = (dl + tl + excl).quantize(Q2, rounding=ROUND_HALF_UP)
    req_crr = (ndtl * _d(crr_pct, "crr_pct") / HUNDRED).quantize(Q2, rounding=ROUND_HALF_UP)
    req_slr = (ndtl * _d(slr_pct, "slr_pct") / HUNDRED).quantize(Q2, rounding=ROUND_HALF_UP)

    crr_shortfall = max(Decimal("0.00"), req_crr - crr_held)
    slr_shortfall = max(Decimal("0.00"), req_slr - slr_held)

    return {
        "recalculated_ndtl": _q2(ndtl),
        "required_crr": _q2(req_crr),
        "actual_crr_cash": _q2(crr_held),
        "crr_shortfall": _q2(crr_shortfall),
        "required_slr": _q2(req_slr),
        "actual_slr_assets": _q2(slr_held),
        "slr_shortfall": _q2(slr_shortfall),
        "maintenance_default": crr_shortfall > 0 or slr_shortfall > 0,
        "status": "FAIL" if (crr_shortfall > 0 or slr_shortfall > 0) else "PASS",
    }


def analyze_alm_buckets(
    buckets: Sequence[Dict[str, Any]],
    tolerance_limit_pct: Any = "-20.00",
) -> Dict[str, Any]:
    """Compute cumulative ALM liquidity mismatch across maturity buckets vs regulatory tolerance."""
    tol = _d(tolerance_limit_pct, "tolerance_limit_pct")
    cumulative_gap = Decimal("0.00")
    cumulative_outflow = Decimal("0.00")
    evaluated: List[Dict[str, Any]] = []
    breaches: List[str] = []

    for b in buckets:
        inflow = _d(b.get("inflows", "0.00"), "inflows")
        outflow = _d(b.get("outflows", "0.00"), "outflows")
        gap = inflow - outflow
        cumulative_gap += gap
        cumulative_outflow += outflow
        cum_pct = ((cumulative_gap / cumulative_outflow) * HUNDRED).quantize(Q2, rounding=ROUND_HALF_UP) if cumulative_outflow > 0 else Decimal("0.00")
        is_breach = cum_pct < tol
        if is_breach:
            breaches.append(str(b.get("bucket", "")))
        evaluated.append({
            "bucket": b.get("bucket", ""),
            "net_gap": _q2(gap),
            "cumulative_gap": _q2(cumulative_gap),
            "cumulative_mismatch_pct": _q2(cum_pct),
            "breaches_tolerance": is_breach,
        })

    return {
        "tolerance_limit_pct": _q2(tol),
        "buckets": evaluated,
        "breached_buckets": breaches,
        "status": "FAIL" if breaches else "PASS",
    }


# ---------------------------------------------------------------------------
# 4. Financial Crime, AML/KYC & Sanctions Compliance
# ---------------------------------------------------------------------------

def detect_structuring_smurfing(
    deposits: Sequence[Dict[str, Any]],
    reporting_threshold: Any = "10000.00",
    near_ratio: Any = "0.90",
) -> Dict[str, Any]:
    """Flag potential cash structuring/smurfing just below CTR reporting threshold."""
    thresh = _d(reporting_threshold, "reporting_threshold")
    low_bound = (thresh * _d(near_ratio, "near_ratio")).quantize(Q2, rounding=ROUND_HALF_UP)
    flagged: List[Dict[str, Any]] = []
    total_flagged = Decimal("0.00")

    for idx, d in enumerate(deposits, start=1):
        amt = _d(d.get("amount", "0.00"), f"deposit[{idx}].amount")
        if low_bound <= amt < thresh:
            total_flagged += amt
            flagged.append({
                "index": idx,
                "date": d.get("date", ""),
                "branch": d.get("branch", ""),
                "amount": _q2(amt),
            })

    sar_recommended = len(flagged) >= 2 and total_flagged >= thresh
    return {
        "reporting_threshold": _q2(thresh),
        "structuring_band_min": _q2(low_bound),
        "flagged_count": len(flagged),
        "total_structured_amount": _q2(total_flagged),
        "flagged_deposits": flagged,
        "sar_str_escalation_recommended": sar_recommended,
        "status": "FAIL" if sar_recommended else ("REVIEW" if flagged else "PASS"),
    }


# ---------------------------------------------------------------------------
# 5. Internal Controls, Governance & IT/Operational Resilience
# ---------------------------------------------------------------------------

DEFAULT_SOD_CONFLICTS: Tuple[Tuple[str, str], ...] = (
    ("Create Vendor/Beneficiary", "Approve Payment"),
    ("Create User", "Approve Access"),
    ("Post Journal Entry", "Approve Journal Entry"),
    ("Modify Master Data", "Execute Settlement"),
)


def check_sod_conflicts(
    access_matrix: Sequence[Dict[str, Any]],
    conflict_pairs: Optional[Sequence[Tuple[str, str]]] = None,
) -> Dict[str, Any]:
    """Identify Segregation of Duties (SoD) conflicts in a user-access matrix."""
    pairs = conflict_pairs or DEFAULT_SOD_CONFLICTS
    conflicts: List[Dict[str, Any]] = []

    for row in access_matrix:
        user = row.get("user") or row.get("role") or "Unknown"
        perms = {str(p).strip().lower() for p in (row.get("permissions") or [])}
        for p1, p2 in pairs:
            if p1.lower() in perms and p2.lower() in perms:
                conflicts.append({
                    "user": user,
                    "conflicting_permissions": [p1, p2],
                    "deficiency_classification": "MATERIAL_WEAKNESS" if "payment" in p2.lower() else "SIGNIFICANT_DEFICIENCY",
                })

    return {
        "users_checked": len(access_matrix),
        "conflict_count": len(conflicts),
        "conflicts": conflicts,
        "status": "FAIL" if conflicts else "PASS",
    }


# ---------------------------------------------------------------------------
# 6. Statutory & Regulatory Reporting (US Reg E, India MOC)
# ---------------------------------------------------------------------------

def _business_days_between(start_dt: datetime, end_dt: datetime) -> int:
    if end_dt <= start_dt:
        return 0
    days = 0
    cur = start_dt + timedelta(days=1)
    while cur <= end_dt:
        if cur.weekday() < 5:
            days += 1
        cur += timedelta(days=1)
    return days


def check_reg_e_timelines(
    reported_date: str,
    provisional_credit_date: Optional[str],
    investigation_closed_date: Optional[str],
    provisional_limit_bdays: int = 10,
    resolution_limit_cdays: int = 45,
) -> Dict[str, Any]:
    """Check US Regulation E (12 CFR 1005.11) error-resolution timelines."""
    rep_dt = datetime.strptime(reported_date, "%Y-%m-%d")
    prov_dt = datetime.strptime(provisional_credit_date, "%Y-%m-%d") if provisional_credit_date else None
    close_dt = datetime.strptime(investigation_closed_date, "%Y-%m-%d") if investigation_closed_date else None

    prov_bdays = _business_days_between(rep_dt, prov_dt) if prov_dt else None
    close_cdays = (close_dt - rep_dt).days if close_dt else None

    prov_violation = prov_bdays is not None and prov_bdays > provisional_limit_bdays
    close_violation = close_cdays is not None and close_cdays > resolution_limit_cdays

    return {
        "reported_date": reported_date,
        "provisional_credit_date": provisional_credit_date,
        "provisional_business_days": prov_bdays,
        "provisional_limit_business_days": provisional_limit_bdays,
        "provisional_credit_violation": prov_violation,
        "investigation_closed_date": investigation_closed_date,
        "resolution_calendar_days": close_cdays,
        "resolution_limit_calendar_days": resolution_limit_cdays,
        "final_resolution_violation": close_violation,
        "status": "FAIL" if (prov_violation or close_violation) else "PASS",
    }


def compute_moc_reversal(
    unrealized_interest_total: Any,
    account_count: int = 1,
    currency: str = "INR",
) -> Dict[str, Any]:
    """Compute Indian Statutory Audit Memorandum of Changes (MOC) entry to reverse unrealized NPA interest."""
    amt = _d(unrealized_interest_total, "unrealized_interest_total")
    return {
        "currency": currency,
        "affected_accounts": account_count,
        "reversal_amount": _q2(amt),
        "journal_entry": {
            "debit_account": "Interest Income - Advances (P&L)",
            "credit_account": "Unrealized Interest / Interest Suspense (NPA)",
            "amount": _q2(amt),
        },
        "pnl_impact": f"-{currency} {_q2(amt)}",
        "status": "FAIL" if amt > Decimal("0.00") else "PASS",
    }
