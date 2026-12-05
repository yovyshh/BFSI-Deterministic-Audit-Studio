"""
Deterministic Running Balance Verification Engine.

Validates every transaction with a reported running_balance:
  Expected Balance = Previous Balance + Credit - Debit

After a mismatch on row i, advances Previous Balance using the reported balance
of row i so a single error does not cascade into false-positive failures on all
subsequent rows.
"""

from __future__ import annotations

from decimal import Decimal
from typing import Any, Dict, List, Optional

from config import DEFAULT_VARIANCE_TOLERANCE, ZERO_DECIMAL
from schemas.document import FinancialDocument
from schemas.money import format_money


class BalanceEngine:
    """Row-by-row running balance verifier."""

    @staticmethod
    def verify_running_balances(
        doc: FinancialDocument,
        tolerance: Decimal = DEFAULT_VARIANCE_TOLERANCE,
    ) -> Dict[str, Any]:
        txns_with_rb = [t for t in doc.transactions if t.running_balance is not None]
        if not txns_with_rb:
            return {
                "applicable": False,
                "checked_count": 0,
                "mismatch_count": 0,
                "mismatches": [],
                "unanchored_rows": [],
                "missing_amount_rows": [],
            }

        prev_balance: Optional[Decimal] = doc.opening_balance
        checked_count = 0
        mismatches: List[Dict[str, Any]] = []
        unanchored_rows: List[Dict[str, Any]] = []
        missing_amount_rows: List[Dict[str, Any]] = []

        for idx, txn in enumerate(doc.transactions):
            if txn.debit is None and txn.credit is None:
                missing_amount_rows.append(txn.provenance_dict())
                prev_balance = txn.running_balance
                continue

            dr = txn.debit if txn.debit is not None else ZERO_DECIMAL
            cr = txn.credit if txn.credit is not None else ZERO_DECIMAL

            if prev_balance is None:
                if txn.running_balance is not None:
                    prev_balance = txn.running_balance
                    unanchored_rows.append(txn.provenance_dict())
                continue

            expected = prev_balance + cr - dr
            if txn.running_balance is not None:
                checked_count += 1
                variance = expected - txn.running_balance
                if abs(variance) > tolerance:
                    mismatches.append(
                        {
                            "transaction_id": txn.transaction_id,
                            "row_index": idx,
                            "previous_balance": format_money(prev_balance, doc.currency),
                            "credit": format_money(cr, doc.currency),
                            "debit": format_money(dr, doc.currency),
                            "expected_balance": format_money(expected, doc.currency),
                            "reported_balance": format_money(txn.running_balance, doc.currency),
                            "variance": format_money(variance, doc.currency),
                            "provenance": txn.provenance_dict(),
                        }
                    )
                prev_balance = txn.running_balance
            else:
                prev_balance = expected

        return {
            "applicable": True,
            "checked_count": checked_count,
            "mismatch_count": len(mismatches),
            "mismatches": mismatches,
            "unanchored_rows": unanchored_rows,
            "missing_amount_rows": missing_amount_rows,
        }
