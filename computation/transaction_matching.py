"""
Deterministic Transaction Matching & Missing-Entry Engine.

Supports:
  1. Two-document comparison (bank statement vs. cash book, ledger, invoice vs.
     payment, or two versions) with explicit reference/date/direction/amount rules.
  2. Missing-entry detection ONLY against an explicit expected reference list or
     a comparison dataset (never assuming numeric reference gaps prove missing rows).
"""

from __future__ import annotations

from collections import defaultdict
from decimal import Decimal
from typing import Any, Dict, List, Optional, Tuple

from config import ZERO_DECIMAL
from schemas.document import FinancialDocument
from schemas.money import format_money
from schemas.transaction import TransactionRecord


class TransactionMatchingEngine:
    """Explicit deterministic cross-document matcher and missing-entry detector."""

    @staticmethod
    def _norm_ref(ref: Optional[str]) -> Optional[str]:
        if ref is None:
            return None
        s = ref.strip().upper()
        return s if s else None

    @staticmethod
    def _direction_and_amount(txn: TransactionRecord) -> Tuple[str, Decimal]:
        if txn.debit is None and txn.credit is None:
            return "MISSING", ZERO_DECIMAL
        dr = txn.debit if txn.debit is not None else ZERO_DECIMAL
        cr = txn.credit if txn.credit is not None else ZERO_DECIMAL
        if dr > ZERO_DECIMAL and cr > ZERO_DECIMAL:
            return "BOTH", cr - dr
        if cr > ZERO_DECIMAL:
            return "CREDIT", cr
        if dr > ZERO_DECIMAL:
            return "DEBIT", dr
        return "ZERO", ZERO_DECIMAL

    @classmethod
    def compare_documents(cls, left: FinancialDocument, right: FinancialDocument) -> Dict[str, Any]:
        left_by_ref: Dict[str, List[TransactionRecord]] = defaultdict(list)
        right_by_ref: Dict[str, List[TransactionRecord]] = defaultdict(list)
        left_no_ref: List[TransactionRecord] = []
        right_no_ref: List[TransactionRecord] = []

        for t in left.transactions:
            nr = cls._norm_ref(t.reference)
            if nr:
                left_by_ref[nr].append(t)
            else:
                left_no_ref.append(t)

        for t in right.transactions:
            nr = cls._norm_ref(t.reference)
            if nr:
                right_by_ref[nr].append(t)
            else:
                right_no_ref.append(t)

        matched: List[Dict[str, Any]] = []
        conflicting: List[Dict[str, Any]] = []
        ambiguous: List[Dict[str, Any]] = []
        unmatched_left: List[Dict[str, Any]] = []
        unmatched_right: List[Dict[str, Any]] = []

        for ref in sorted(set(left_by_ref.keys()) | set(right_by_ref.keys())):
            l_list = left_by_ref.get(ref, [])
            r_list = right_by_ref.get(ref, [])

            if len(l_list) == 1 and len(r_list) == 1:
                lt, rt = l_list[0], r_list[0]
                ld, la = cls._direction_and_amount(lt)
                rd, ra = cls._direction_and_amount(rt)
                diffs = []
                if lt.date != rt.date:
                    diffs.append(f"date ({lt.date} vs {rt.date})")
                if ld != rd:
                    diffs.append(f"direction ({ld} vs {rd})")
                if la != ra:
                    diffs.append(
                        f"amount ({format_money(la, left.currency)} vs {format_money(ra, right.currency)})"
                    )

                if not diffs:
                    matched.append(
                        {
                            "reference": ref,
                            "left_transaction_id": lt.transaction_id,
                            "right_transaction_id": rt.transaction_id,
                            "date": lt.date,
                            "direction": ld,
                            "amount": format_money(la, left.currency),
                        }
                    )
                else:
                    conflicting.append(
                        {
                            "reference": ref,
                            "differences": diffs,
                            "left_transaction_id": lt.transaction_id,
                            "right_transaction_id": rt.transaction_id,
                            "left_amount": format_money(la, left.currency),
                            "right_amount": format_money(ra, right.currency),
                            "left_date": lt.date,
                            "right_date": rt.date,
                        }
                    )
            elif l_list and r_list:
                ambiguous.append(
                    {
                        "reason": "DUPLICATE_REFERENCE_MULTI_MATCH",
                        "reference": ref,
                        "left_transaction_ids": [t.transaction_id for t in l_list],
                        "right_transaction_ids": [t.transaction_id for t in r_list],
                    }
                )
            elif l_list:
                for lt in l_list:
                    ld, la = cls._direction_and_amount(lt)
                    unmatched_left.append(
                        {
                            "reference": ref,
                            "transaction_id": lt.transaction_id,
                            "date": lt.date,
                            "direction": ld,
                            "amount": format_money(la, left.currency),
                        }
                    )
            else:
                for rt in r_list:
                    rd, ra = cls._direction_and_amount(rt)
                    unmatched_right.append(
                        {
                            "reference": ref,
                            "transaction_id": rt.transaction_id,
                            "date": rt.date,
                            "direction": rd,
                            "amount": format_money(ra, right.currency),
                        }
                    )

        # Unreferenced rows: never auto-match silently; classify matching tuples as AMBIGUOUS
        right_sig: Dict[Tuple[str, str, str], List[TransactionRecord]] = defaultdict(list)
        for rt in right_no_ref:
            rd, ra = cls._direction_and_amount(rt)
            right_sig[(rt.date.strip(), rd, format_money(ra, right.currency) or "0.00")].append(rt)

        paired_right_ids: set[str] = set()
        for lt in left_no_ref:
            ld, la = cls._direction_and_amount(lt)
            sig = (lt.date.strip(), ld, format_money(la, left.currency) or "0.00")
            cands = right_sig.get(sig, [])
            if cands:
                for c in cands:
                    paired_right_ids.add(c.transaction_id)
                ambiguous.append(
                    {
                        "reason": "UNREFERENCED_VALUE_CANDIDATE",
                        "left_transaction_id": lt.transaction_id,
                        "right_candidate_ids": [c.transaction_id for c in cands],
                        "date": sig[0],
                        "direction": sig[1],
                        "amount": sig[2],
                    }
                )
            else:
                unmatched_left.append(
                    {
                        "reference": None,
                        "transaction_id": lt.transaction_id,
                        "date": lt.date,
                        "direction": ld,
                        "amount": format_money(la, left.currency),
                    }
                )

        for rt in right_no_ref:
            if rt.transaction_id not in paired_right_ids:
                rd, ra = cls._direction_and_amount(rt)
                unmatched_right.append(
                    {
                        "reference": None,
                        "transaction_id": rt.transaction_id,
                        "date": rt.date,
                        "direction": rd,
                        "amount": format_money(ra, right.currency),
                    }
                )

        return {
            "left_document_id": left.document_id,
            "right_document_id": right.document_id,
            "currency_match": left.currency == right.currency,
            "left_currency": left.currency,
            "right_currency": right.currency,
            "matched_count": len(matched),
            "conflicting_count": len(conflicting),
            "ambiguous_count": len(ambiguous),
            "unmatched_left_count": len(unmatched_left),
            "unmatched_right_count": len(unmatched_right),
            "matched": matched,
            "conflicting": conflicting,
            "ambiguous": ambiguous,
            "unmatched_left": unmatched_left,
            "unmatched_right": unmatched_right,
        }

    @classmethod
    def detect_missing_entries(
        cls,
        doc: FinancialDocument,
        expected_references: Optional[List[str]] = None,
        comparison_doc: Optional[FinancialDocument] = None,
    ) -> Dict[str, Any]:
        exp_refs = expected_references if expected_references is not None else doc.expected_references
        if not exp_refs and comparison_doc is None:
            return {
                "applicable": False,
                "missing_from_expected": [],
                "missing_from_comparison": [],
                "ambiguous_unreferenced": [],
            }

        observed = {cls._norm_ref(t.reference) for t in doc.transactions if cls._norm_ref(t.reference)}

        missing_exp = [
            {"missing_reference": ref, "source": "expected_references"}
            for ref in (exp_refs or [])
            if cls._norm_ref(ref) and cls._norm_ref(ref) not in observed
        ]

        missing_cmp: List[Dict[str, Any]] = []
        ambiguous_unref: List[Dict[str, Any]] = []
        if comparison_doc is not None:
            for bt in comparison_doc.transactions:
                br = cls._norm_ref(bt.reference)
                bd, ba = cls._direction_and_amount(bt)
                if br:
                    if br not in observed:
                        missing_cmp.append(
                            {
                                "missing_reference": bt.reference,
                                "baseline_document_id": comparison_doc.document_id,
                                "baseline_transaction_id": bt.transaction_id,
                                "date": bt.date,
                                "direction": bd,
                                "amount": format_money(ba, comparison_doc.currency),
                            }
                        )
                else:
                    ambiguous_unref.append(
                        {
                            "baseline_transaction_id": bt.transaction_id,
                            "date": bt.date,
                            "direction": bd,
                            "amount": format_money(ba, comparison_doc.currency),
                        }
                    )

        return {
            "applicable": True,
            "missing_from_expected": missing_exp,
            "missing_from_comparison": missing_cmp,
            "ambiguous_unreferenced": ambiguous_unref,
        }
