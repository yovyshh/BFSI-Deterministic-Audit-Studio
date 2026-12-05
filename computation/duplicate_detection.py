"""
Deterministic Duplicate Detection Engine.

Distinguishes:
  - exact_duplicates     : identical non-empty reference + date + direction +
                           amount + normalized description.
  - reference_collisions : identical non-empty reference with differing details.
  - potential_duplicates : identical (date, direction, amount) with different
                           or missing references (requires human verification;
                           matching amounts alone never prove duplication).
"""

from __future__ import annotations

import re
from collections import defaultdict
from decimal import Decimal
from typing import Any, Dict, List, Optional, Tuple

from config import ZERO_DECIMAL
from schemas.document import DocumentProfile, FinancialDocument
from schemas.money import format_money
from schemas.transaction import TransactionRecord


class DuplicateDetectionEngine:
    """Separately identifies exact duplicates, reference collisions, and potential duplicates."""

    @staticmethod
    def _norm(text: Optional[str]) -> str:
        if not text:
            return ""
        return re.sub(r"\s+", " ", text.strip().upper())

    @staticmethod
    def _dir_amt(txn: TransactionRecord) -> Tuple[str, Decimal]:
        dr = txn.debit if txn.debit is not None else ZERO_DECIMAL
        cr = txn.credit if txn.credit is not None else ZERO_DECIMAL
        if cr > ZERO_DECIMAL and dr == ZERO_DECIMAL:
            return "CREDIT", cr
        if dr > ZERO_DECIMAL and cr == ZERO_DECIMAL:
            return "DEBIT", dr
        return "OTHER", max(dr, cr)

    @classmethod
    def detect(cls, doc: FinancialDocument) -> Dict[str, Any]:
        exact_groups: Dict[Tuple[str, str, str, str, str], List[TransactionRecord]] = defaultdict(list)
        ref_groups: Dict[str, List[TransactionRecord]] = defaultdict(list)
        val_groups: Dict[Tuple[str, str, str], List[TransactionRecord]] = defaultdict(list)

        is_invoice = doc.document_profile == DocumentProfile.INVOICE_OR_LEDGER
        for txn in doc.transactions:
            if txn.is_subtotal_row or (txn.section or "").upper() == "TAX":
                continue
            direction, amount = cls._dir_amt(txn)
            amt_s = format_money(amount, doc.currency) or "0.00"
            d_norm = (txn.date or "").strip()
            r_norm = cls._norm(txn.reference)
            desc_norm = cls._norm(txn.description)

            if is_invoice:
                acct_norm = cls._norm(txn.account_code)
                qty_s = str(txn.quantity) if txn.quantity is not None else ""
                rate_s = format_money(txn.unit_rate, doc.currency) or ""
                exact_groups[(acct_norm, f"{qty_s}|{rate_s}", direction, amt_s, desc_norm)].append(txn)
            else:
                if r_norm:
                    ref_groups[r_norm].append(txn)
                    exact_groups[(r_norm, d_norm, direction, amt_s, desc_norm)].append(txn)

                if direction in {"CREDIT", "DEBIT"}:
                    val_groups[(d_norm, direction, amt_s)].append(txn)

        exact_duplicates: List[Dict[str, Any]] = []
        exact_ids: set[str] = set()
        excess_duplicate_row_uids: List[str] = []
        excess_debits_total = ZERO_DECIMAL
        excess_credits_total = ZERO_DECIMAL

        for key, txns in exact_groups.items():
            if len(txns) > 1:
                for t in txns:
                    exact_ids.add(t.transaction_id)
                uids = [t.row_uid or t.transaction_id for t in txns]
                kept_uid = uids[0]
                excess_uids = uids[1:]
                excess_duplicate_row_uids.extend(excess_uids)
                unit_amt = Decimal(key[3])
                excess_amt = unit_amt * Decimal(len(excess_uids))
                if key[2] == "DEBIT":
                    excess_debits_total += excess_amt
                elif key[2] == "CREDIT":
                    excess_credits_total += excess_amt
                exact_duplicates.append(
                    {
                        "category": "EXACT_DUPLICATE",
                        "reference": key[0],
                        "date": key[1],
                        "direction": key[2],
                        "amount": key[3],
                        "description": key[4],
                        "transaction_ids": [t.transaction_id for t in txns],
                        "row_uids": uids,
                        "kept_row_uid": kept_uid,
                        "excess_row_uids": excess_uids,
                        "excess_amount": format_money(excess_amt, doc.currency) or "0.00",
                        "count": len(txns),
                    }
                )

        reference_collisions: List[Dict[str, Any]] = []
        for ref, txns in ref_groups.items():
            if len(txns) > 1 and any(t.transaction_id not in exact_ids for t in txns):
                reference_collisions.append(
                    {
                        "category": "REFERENCE_COLLISION",
                        "reference": ref,
                        "transaction_ids": [t.transaction_id for t in txns],
                        "count": len(txns),
                    }
                )

        potential_duplicates: List[Dict[str, Any]] = []
        for key, txns in val_groups.items():
            if len(txns) > 1:
                unique_refs = {cls._norm(t.reference) for t in txns if cls._norm(t.reference)}
                all_exact_same_ref = all(t.transaction_id in exact_ids for t in txns) and len(unique_refs) == 1
                if not all_exact_same_ref:
                    potential_duplicates.append(
                        {
                            "category": "POTENTIAL_DUPLICATE",
                            "date": key[0],
                            "direction": key[1],
                            "amount": key[2],
                            "transaction_ids": [t.transaction_id for t in txns],
                            "references": [t.reference for t in txns],
                            "count": len(txns),
                            "note": "Matching date, direction, and amount require manual verification; not proof of duplication.",
                        }
                    )

        return {
            "exact_duplicate_groups": len(exact_duplicates),
            "reference_collision_groups": len(reference_collisions),
            "potential_duplicate_groups": len(potential_duplicates),
            "exact_duplicates": exact_duplicates,
            "duplicate_groups": exact_duplicates,
            "excess_duplicate_row_uids": excess_duplicate_row_uids,
            "excess_duplicate_debits_total": format_money(excess_debits_total, doc.currency) or "0.00",
            "excess_duplicate_credits_total": format_money(excess_credits_total, doc.currency) or "0.00",
            "reference_collisions": reference_collisions,
            "potential_duplicates": potential_duplicates,
        }
