"""
Deterministic Aggregation & Transaction Analytics Engine.

Computes exact Decimal totals, counts, averages, highest/lowest transactions,
daily totals, monthly totals, channel groupings, and date-range summaries.
"""

from __future__ import annotations

from collections import defaultdict
from decimal import Decimal
from typing import Any, Dict, List, Optional

from config import ZERO_DECIMAL
from schemas.document import DocumentProfile, FinancialDocument
from schemas.money import format_money
from schemas.transaction import TransactionRecord
from .arithmetic_engine import ArithmeticEngine


class AggregationEngine:
    """Computes precomputed and conditional Decimal financial aggregates."""

    CHANNEL_KEYWORDS = ("UPI", "NEFT", "IMPS", "RTGS", "ACH", "ATM", "CDM", "CHEQUE", "CHQ", "CARD", "CASH")

    @classmethod
    def classify_channel(cls, txn: TransactionRecord) -> str:
        text = f"{txn.reference or ''} {txn.description or ''}".upper()
        for kw in cls.CHANNEL_KEYWORDS:
            if kw in text:
                return "CHEQUE" if kw == "CHQ" else kw
        return "OTHER"

    @classmethod
    def compute_aggregates(cls, doc: FinancialDocument) -> Dict[str, Any]:
        credits: List[Decimal] = []
        debits: List[Decimal] = []
        all_positive: List[Decimal] = []
        credit_txns: List[TransactionRecord] = []
        debit_txns: List[TransactionRecord] = []
        zero_count = 0
        missing_count = 0
        subtotal_count = 0

        daily: Dict[str, Dict[str, Decimal]] = defaultdict(
            lambda: {"credits": ZERO_DECIMAL, "debits": ZERO_DECIMAL, "count": Decimal(0)}
        )
        monthly: Dict[str, Dict[str, Decimal]] = defaultdict(
            lambda: {"credits": ZERO_DECIMAL, "debits": ZERO_DECIMAL, "count": Decimal(0)}
        )
        channels: Dict[str, Dict[str, Any]] = defaultdict(
            lambda: {"credits": ZERO_DECIMAL, "debits": ZERO_DECIMAL, "count": 0}
        )

        for txn in doc.transactions:
            if txn.is_subtotal_row or (txn.section or "").upper() == "TAX":
                subtotal_count += 1
                continue

            if txn.is_blank_amount or (txn.debit is None and txn.credit is None):
                missing_count += 1
                continue

            dr = txn.debit if txn.debit is not None else ZERO_DECIMAL
            cr = txn.credit if txn.credit is not None else ZERO_DECIMAL

            if dr == ZERO_DECIMAL and cr == ZERO_DECIMAL:
                zero_count += 1

            allow_signed = doc.document_profile != DocumentProfile.BANK_STATEMENT
            if cr > ZERO_DECIMAL or (allow_signed and cr != ZERO_DECIMAL):
                credits.append(cr)
                all_positive.append(abs(cr))
                credit_txns.append(txn)
            if dr > ZERO_DECIMAL or (allow_signed and dr != ZERO_DECIMAL):
                debits.append(dr)
                all_positive.append(abs(dr))
                debit_txns.append(txn)

            date_key = txn.date.strip() if len(txn.date.strip()) == 10 else "UNKNOWN"
            daily[date_key]["credits"] += cr
            daily[date_key]["debits"] += dr
            daily[date_key]["count"] += Decimal(1)

            month_key = date_key[:7] if len(date_key) == 10 else "UNKNOWN"
            monthly[month_key]["credits"] += cr
            monthly[month_key]["debits"] += dr
            monthly[month_key]["count"] += Decimal(1)

            ch = cls.classify_channel(txn)
            channels[ch]["credits"] += cr
            channels[ch]["debits"] += dr
            channels[ch]["count"] += 1

        total_credits = ArithmeticEngine.add(credits)
        total_debits = ArithmeticEngine.add(debits)
        net_movement = ArithmeticEngine.subtract(total_credits, total_debits)
        gross_volume = ArithmeticEngine.add([total_credits, total_debits])

        def _txn_highlight(txns: List[TransactionRecord], is_credit: bool, take_max: bool) -> Optional[Dict[str, Any]]:
            if not txns:
                return None
            key_fn = (lambda t: t.credit or ZERO_DECIMAL) if is_credit else (lambda t: t.debit or ZERO_DECIMAL)
            chosen = max(txns, key=key_fn) if take_max else min(txns, key=key_fn)
            amt = key_fn(chosen)
            return {
                "transaction_id": chosen.transaction_id,
                "date": chosen.date,
                "reference": chosen.reference,
                "description": chosen.description,
                "amount": format_money(amt, doc.currency),
            }

        daily_formatted = {
            k: {
                "credits": format_money(v["credits"], doc.currency) or "0.00",
                "debits": format_money(v["debits"], doc.currency) or "0.00",
                "net": format_money(v["credits"] - v["debits"], doc.currency) or "0.00",
                "count": str(int(v["count"])),
            }
            for k, v in sorted(daily.items())
        }
        monthly_formatted = {
            k: {
                "credits": format_money(v["credits"], doc.currency) or "0.00",
                "debits": format_money(v["debits"], doc.currency) or "0.00",
                "net": format_money(v["credits"] - v["debits"], doc.currency) or "0.00",
                "count": str(int(v["count"])),
            }
            for k, v in sorted(monthly.items())
        }
        channels_formatted = {
            k: {
                "count": v["count"],
                "credits": format_money(v["credits"], doc.currency) or "0.00",
                "debits": format_money(v["debits"], doc.currency) or "0.00",
            }
            for k, v in sorted(channels.items())
        }

        return {
            "total_credits": total_credits,
            "total_debits": total_debits,
            "net_movement": net_movement,
            "gross_volume": gross_volume,
            "transaction_count": len(doc.transactions),
            "credit_transaction_count": len(credit_txns),
            "debit_transaction_count": len(debit_txns),
            "zero_value_transaction_count": zero_count,
            "missing_amount_transaction_count": missing_count,
            "highest_credit": _txn_highlight(credit_txns, is_credit=True, take_max=True),
            "highest_debit": _txn_highlight(debit_txns, is_credit=False, take_max=True),
            "lowest_credit": _txn_highlight(credit_txns, is_credit=True, take_max=False),
            "lowest_debit": _txn_highlight(debit_txns, is_credit=False, take_max=False),
            "average_transaction_value": ArithmeticEngine.average(all_positive, doc.currency),
            "average_credit_value": ArithmeticEngine.average(credits, doc.currency),
            "average_debit_value": ArithmeticEngine.average(debits, doc.currency),
            "daily_totals": daily_formatted,
            "monthly_totals": monthly_formatted,
            "grouped_by_channel": channels_formatted,
        }
