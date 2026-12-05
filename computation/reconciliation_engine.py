"""
Deterministic Statement Balance Reconciliation Engine.

Formula:
  Expected Closing Balance = Opening Balance + Total Credits - Total Debits
  Variance = Expected Closing Balance - Reported Closing Balance
"""

from __future__ import annotations

from decimal import Decimal
from typing import Any, Dict, Optional

from config import DEFAULT_VARIANCE_TOLERANCE, ZERO_DECIMAL
from schemas.document import FinancialDocument
from schemas.money import format_money


class ReconciliationEngine:
    """Computes opening/closing reconciliation using strict Python Decimal."""

    @staticmethod
    def reconcile(
        doc: FinancialDocument,
        tolerance: Decimal = DEFAULT_VARIANCE_TOLERANCE,
    ) -> Dict[str, Any]:
        total_credits = ZERO_DECIMAL
        total_debits = ZERO_DECIMAL
        for txn in doc.transactions:
            if txn.credit is not None:
                total_credits += txn.credit
            if txn.debit is not None:
                total_debits += txn.debit

        expected_closing: Optional[Decimal] = None
        variance: Optional[Decimal] = None
        reconciled: Optional[bool] = None

        if doc.opening_balance is not None:
            expected_closing = doc.opening_balance + total_credits - total_debits
            if doc.reported_closing_balance is not None:
                variance = expected_closing - doc.reported_closing_balance
                reconciled = abs(variance) <= tolerance

        return {
            "opening_balance": doc.opening_balance,
            "reported_closing_balance": doc.reported_closing_balance,
            "total_credits": total_credits,
            "total_debits": total_debits,
            "expected_closing_balance": expected_closing,
            "variance": variance,
            "reconciled": reconciled,
            "formatted": {
                "opening_balance": format_money(doc.opening_balance, doc.currency),
                "total_credits": format_money(total_credits, doc.currency),
                "total_debits": format_money(total_debits, doc.currency),
                "expected_closing_balance": format_money(expected_closing, doc.currency),
                "reported_closing_balance": format_money(doc.reported_closing_balance, doc.currency),
                "variance": format_money(variance, doc.currency),
            },
        }
