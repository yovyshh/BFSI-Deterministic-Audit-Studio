"""
Deterministic Income & Expenditure / T-Account Statement Analyzer.

Computes exact Python `Decimal` metrics across all 5 institutional audit checks:
  1. Footing verification & Net Surplus distortion (BAL-001)
  2. Blank (NULL) vs explicit zero (0.00) completeness & OCR space-decimal impact (QUAL-001)
  3. Pass-through contra-entry stripping & true operating burn ratios (RATIO-001)
  4. Opaque lump-sum concentration vs itemized operational basket (ANOM-001)
  5. Bank reconcilability (MISSING_CASH_BASIS) & revenue-leakage red flags (COMP-001)
"""

from __future__ import annotations

import re
from decimal import Decimal, ROUND_HALF_UP
from typing import Any, Dict, List, Optional

from schemas.document import FinancialDocument

Q2 = Decimal("0.01")
HUNDRED = Decimal("100")


def _q2(v: Decimal) -> str:
    return str(v.quantize(Q2, rounding=ROUND_HALF_UP))


def _pct(part: Decimal, whole: Decimal) -> str:
    if whole <= Decimal("0.00"):
        return "0.00"
    return _q2((part / whole) * HUNDRED)


def analyze_income_expenditure(doc: FinancialDocument) -> Dict[str, Any]:
    """Run all 5 deterministic Income & Expenditure audit checks on a stored FinancialDocument."""
    income_rows: List[Dict[str, Any]] = []
    expenditure_rows: List[Dict[str, Any]] = []
    blank_null_items: List[Dict[str, Any]] = []
    explicit_zero_items: List[Dict[str, Any]] = []
    space_decimal_items: List[Dict[str, Any]] = []

    calc_income = Decimal("0.00")
    calc_expenditure = Decimal("0.00")

    for t in doc.transactions:
        rf = t.raw_fields or {}
        side = rf.get("side")
        if side not in {"income", "expenditure"}:
            # Infer side from credit vs debit if not tagged
            cr = t.credit if t.credit is not None else Decimal("0.00")
            dr = t.debit if t.debit is not None else Decimal("0.00")
            side = "income" if (cr > 0 or (t.transaction_id or "").startswith("INC")) else "expenditure"

        is_blank = bool(rf.get("is_blank_null"))
        raw_amt_txt = str(rf.get("raw_amount_text") or "")
        if not raw_amt_txt and t.raw_extracted_text:
            m_raw = re.search(r"raw_amount='([^']*)'", t.raw_extracted_text)
            if m_raw:
                raw_amt_txt = m_raw.group(1)
        sl_no = rf.get("sl_no") or t.reference or t.transaction_id

        if side == "income":
            amt = t.credit
            if amt is None or is_blank:
                blank_null_items.append({"side": "income", "sl_no": sl_no, "transaction_id": t.transaction_id, "description": t.description})
            else:
                calc_income += amt
                if amt == Decimal("0.00"):
                    explicit_zero_items.append({"side": "income", "sl_no": sl_no, "transaction_id": t.transaction_id, "description": t.description, "raw": raw_amt_txt or "0.00"})
            income_rows.append({"sl_no": sl_no, "transaction_id": t.transaction_id, "description": t.description, "amount": amt, "is_blank": amt is None or is_blank})
        else:
            amt = t.debit
            if amt is None or is_blank:
                blank_null_items.append({"side": "expenditure", "sl_no": sl_no, "transaction_id": t.transaction_id, "description": t.description})
            else:
                calc_expenditure += amt
                if amt == Decimal("0.00"):
                    explicit_zero_items.append({"side": "expenditure", "sl_no": sl_no, "transaction_id": t.transaction_id, "description": t.description, "raw": raw_amt_txt or "0.00"})
            if raw_amt_txt and "." not in raw_amt_txt and re.search(r"\d\s+\d{2}$", raw_amt_txt.strip()):
                naive_val = Decimal(re.sub(r"[^\d]", "", raw_amt_txt) or "0")
                space_decimal_items.append({
                    "side": "expenditure",
                    "sl_no": sl_no,
                    "description": t.description,
                    "raw_printed": raw_amt_txt,
                    "normalized_amount": _q2(amt) if amt is not None else None,
                    "naive_digit_strip_amount": _q2(naive_val),
                    "inflation_delta": _q2(naive_val - (amt or Decimal("0.00"))),
                })
            expenditure_rows.append({"sl_no": sl_no, "transaction_id": t.transaction_id, "description": t.description, "amount": amt, "is_blank": amt is None or is_blank})

    # 1. Footing & Surplus Distortion
    rep_income = doc.reported_total_credits
    rep_expenditure = doc.reported_total_debits
    inc_var = (calc_income - rep_income) if rep_income is not None else None
    exp_var = (calc_expenditure - rep_expenditure) if rep_expenditure is not None else None

    computed_surplus = calc_income - calc_expenditure
    printed_surplus = (rep_income - rep_expenditure) if (rep_income is not None and rep_expenditure is not None) else None
    surplus_overstatement = (printed_surplus - computed_surplus) if printed_surplus is not None else None

    footing_and_surplus = {
        "calculated_income_total": _q2(calc_income),
        "printed_income_total": _q2(rep_income) if rep_income is not None else None,
        "income_variance": _q2(inc_var) if inc_var is not None else None,
        "income_footing_status": "PASS" if inc_var == Decimal("0.00") else ("FAIL" if inc_var is not None else "NOT_RUN"),
        "calculated_expenditure_total": _q2(calc_expenditure),
        "printed_expenditure_total": _q2(rep_expenditure) if rep_expenditure is not None else None,
        "expenditure_variance": _q2(exp_var) if exp_var is not None else None,
        "expenditure_footing_status": "PASS" if exp_var == Decimal("0.00") else ("FAIL" if exp_var is not None else "NOT_RUN"),
        "computed_surplus": _q2(computed_surplus),
        "printed_surplus": _q2(printed_surplus) if printed_surplus is not None else None,
        "surplus_overstatement": _q2(surplus_overstatement) if surplus_overstatement is not None else None,
    }

    # 2. Null vs Zero & OCR Decimal Trap
    completeness_and_ocr = {
        "blank_null_count": len(blank_null_items),
        "blank_null_items": blank_null_items,
        "explicit_zero_count": len(explicit_zero_items),
        "explicit_zero_items": explicit_zero_items,
        "space_decimal_items": space_decimal_items,
    }

    # 3. Contra-Entry / Pass-Through Salary Stripping
    inc_amounts = {r["amount"]: r for r in income_rows if r["amount"] is not None and r["amount"] > Decimal("0.00")}
    contra_entries: List[Dict[str, Any]] = []
    contra_total = Decimal("0.00")
    for er in expenditure_rows:
        amt = er["amount"]
        if amt is not None and amt in inc_amounts:
            ir = inc_amounts[amt]
            if any(k in er["description"].lower() for k in ("salary", "contra", "pass-through")) or amt == ir["amount"]:
                contra_total += amt
                contra_entries.append({
                    "description": er["description"],
                    "amount": _q2(amt),
                    "pct_of_total_income": _pct(amt, calc_income),
                    "pct_of_computed_expenditure": _pct(amt, calc_expenditure),
                })

    adj_income = calc_income - contra_total
    adj_expenditure = calc_expenditure - contra_total
    contra_ids = {c["description"].lower() for c in contra_entries}

    non_salary_exp = [r for r in expenditure_rows if r["amount"] is not None and r["amount"] > 0 and r["description"].lower() not in contra_ids]
    non_salary_inc = [r for r in income_rows if r["amount"] is not None and r["amount"] > 0 and r["description"].lower() not in contra_ids]

    maint_row = next((r for r in non_salary_exp if "maintenance" in r["description"].lower()), None)
    student_fee_row = next((r for r in non_salary_inc if "fee" in r["description"].lower() or "student" in r["description"].lower()), None)

    contra_and_operating_ratios = {
        "contra_entries": contra_entries,
        "contra_total": _q2(contra_total),
        "adjusted_non_salary_inflows": _q2(adj_income),
        "adjusted_non_salary_outflows": _q2(adj_expenditure),
        "adjusted_net_surplus": _q2(adj_income - adj_expenditure),
        "maintenance_cost": _q2(maint_row["amount"]) if maint_row else None,
        "maintenance_pct_of_non_salary_expenditure": _pct(maint_row["amount"], adj_expenditure) if maint_row else None,
        "maintenance_pct_of_student_fees": _pct(maint_row["amount"], student_fee_row["amount"]) if (maint_row and student_fee_row) else None,
    }

    # 4. Opaque Lump-Sum Concentration (e.g. Other Payments 290/297 vs remaining itemized basket)
    lump_row = next((r for r in non_salary_exp if any(k in r["description"].lower() for k in ("other payment", "misc", "sundry", "unclassified"))), None)
    basket_rows = [
        r for r in non_salary_exp
        if r is not lump_row
        and "maintenance" not in r["description"].lower()
        and "water and electricity" not in r["description"].lower()
    ]
    basket_total = sum((r["amount"] for r in basket_rows if r["amount"] is not None), Decimal("0.00"))
    lump_amt = lump_row["amount"] if lump_row and lump_row["amount"] is not None else Decimal("0.00")

    lump_sum_concentration = {
        "lump_sum_item": lump_row["description"] if lump_row else None,
        "lump_sum_amount": _q2(lump_amt) if lump_row else None,
        "lump_sum_pct_of_non_salary_expenditure": _pct(lump_amt, adj_expenditure) if lump_row else None,
        "comparison_basket_count": len(basket_rows),
        "comparison_basket_items": [{"description": r["description"], "amount": _q2(r["amount"])} for r in basket_rows],
        "comparison_basket_total": _q2(basket_total),
        "excess_over_basket": _q2(lump_amt - basket_total) if lump_row else None,
        "excess_pct_over_basket": _pct(lump_amt - basket_total, basket_total) if (lump_row and basket_total > 0) else None,
    }

    # 5. Bank Reconcilability & Revenue-Leakage Red Flags
    has_cash_balances = doc.opening_balance is not None and doc.reported_closing_balance is not None
    leakage_flags = [
        {
            "sl_no": r["sl_no"],
            "description": r["description"],
            "reported_amount": "0.00",
            "red_flag": "Zero revenue reported despite active institutional operations.",
        }
        for r in income_rows
        if r["amount"] == Decimal("0.00")
        and any(k in r["description"].lower() for k in ("canteen", "scrap", "rent", "lease"))
    ]

    reconcilability_and_leakage = {
        "bank_reconcilable": has_cash_balances,
        "status": "PASS" if has_cash_balances else "MISSING_CASH_BASIS",
        "reason": (
            "Opening and closing cash/bank balances are present."
            if has_cash_balances
            else "Income & Expenditure statement omits opening/closing cash & bank balances and Receipts & Payments schedules; cannot verify whether the computed surplus is held in cash or unspent grants."
        ),
        "revenue_leakage_flags": leakage_flags,
    }

    return {
        "document_id": doc.document_id,
        "document_type": doc.document_type,
        "currency": doc.currency,
        "footing_and_surplus": footing_and_surplus,
        "completeness_and_ocr": completeness_and_ocr,
        "contra_and_operating_ratios": contra_and_operating_ratios,
        "lump_sum_concentration": lump_sum_concentration,
        "reconcilability_and_leakage": reconcilability_and_leakage,
    }
