"""
Transaction & Extracted Evidence Repository.

Stores normalized canonical transactions and provenance evidence per document
version, and exposes controlled, parameterized transaction queries (never raw
LLM-generated SQL).
"""

from __future__ import annotations

import json
import uuid
from datetime import date as _dt_date, datetime as _dt_datetime
from decimal import Decimal, ROUND_HALF_UP
from typing import Any, Dict, List, Optional

from schemas.document import FinancialDocument
from schemas.money import format_money, parse_decimal_strict
from schemas.transaction import TransactionRecord
from .database import DatabaseManager


def _to_minor_units(val: Optional[Decimal], currency: str = "") -> Optional[int]:
    if val is None:
        return None
    scale = 0 if (currency or "").upper() == "JPY" else 2
    return int((val * (Decimal(10) ** scale)).quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def _date_to_epoch_day(date_str: str) -> Optional[int]:
    try:
        return (_dt_datetime.strptime(str(date_str or "").strip(), "%Y-%m-%d").date() - _dt_date(1970, 1, 1)).days
    except ValueError:
        return None


class TransactionRepository:
    """Stores and retrieves normalized transactions and extracted evidence."""

    def __init__(self, db: DatabaseManager) -> None:
        self.db = db

    def save_transactions_and_evidence(self, doc: FinancialDocument) -> int:
        """Persist all normalized transactions + raw provenance evidence for doc.version."""
        with self.db.connect() as conn:
            for txn in doc.transactions:
                eff_curr = txn.currency or doc.currency
                eff_amt = txn.amount
                if eff_amt is None and not txn.is_blank_amount:
                    if txn.credit is not None and txn.credit > 0:
                        eff_amt = txn.credit
                    elif txn.debit is not None and txn.debit > 0:
                        eff_amt = txn.debit
                conn.execute(
                    """
                    INSERT INTO transactions (
                        document_id, document_version, transaction_id, row_uid, sl_no, section,
                        txn_date, description, account_code, account_code_prefix, reference, debit, credit, amount,
                        quantity, unit_rate,
                        running_balance, raw_amount_text, is_blank_amount, is_subtotal_row,
                        normalization_warnings_json, currency, source_page, source_bbox_json,
                        raw_extracted_text, extraction_method, extraction_confidence, raw_fields_json,
                        debit_minor, credit_minor, amount_minor, running_balance_minor, txn_epoch_day
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        doc.document_id,
                        doc.version,
                        txn.transaction_id,
                        txn.row_uid or txn.transaction_id,
                        txn.sl_no,
                        txn.section,
                        txn.date,
                        txn.description,
                        txn.account_code,
                        txn.account_code_prefix,
                        txn.reference,
                        format_money(txn.debit, eff_curr),
                        format_money(txn.credit, eff_curr),
                        format_money(txn.amount, eff_curr),
                        str(txn.quantity) if txn.quantity is not None else None,
                        format_money(txn.unit_rate, eff_curr),
                        format_money(txn.running_balance, eff_curr),
                        txn.raw_amount_text,
                        1 if txn.is_blank_amount else 0,
                        1 if txn.is_subtotal_row else 0,
                        json.dumps(txn.normalization_warnings),
                        eff_curr,
                        txn.source_page,
                        json.dumps(txn.source_bbox) if txn.source_bbox is not None else None,
                        txn.raw_extracted_text,
                        txn.extraction_method,
                        txn.extraction_confidence,
                        json.dumps(txn.raw_fields, default=str),
                        _to_minor_units(txn.debit, eff_curr),
                        _to_minor_units(txn.credit, eff_curr),
                        _to_minor_units(eff_amt, eff_curr),
                        _to_minor_units(txn.running_balance, eff_curr),
                        _date_to_epoch_day(txn.date),
                    ),
                )

                ev_id = f"EV-{doc.document_id}-v{doc.version}-{txn.transaction_id or uuid.uuid4().hex[:6]}"
                conn.execute(
                    """
                    INSERT OR REPLACE INTO extracted_evidence (
                        evidence_id, document_id, document_version, transaction_id,
                        page_number, bbox_json, raw_extracted_text, raw_value_json,
                        normalized_value_json, extraction_method, extraction_confidence,
                        rule_id, rule_version, calculation_inputs_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, NULL)
                    """,
                    (
                        ev_id,
                        doc.document_id,
                        doc.version,
                        txn.transaction_id,
                        txn.source_page,
                        json.dumps(txn.source_bbox) if txn.source_bbox is not None else None,
                        txn.raw_extracted_text,
                        json.dumps(txn.raw_fields, default=str),
                        json.dumps(txn.model_dump(mode="json")),
                        txn.extraction_method,
                        txn.extraction_confidence,
                    ),
                )
        return len(doc.transactions)

    def get_transactions(
        self,
        document_id: str,
        version: Optional[int] = None,
    ) -> List[TransactionRecord]:
        with self.db.connect() as conn:
            if version is None:
                row = conn.execute(
                    "SELECT current_version FROM documents WHERE document_id = ?",
                    (document_id,),
                ).fetchone()
                if row is None:
                    return []
                version = int(row["current_version"])

            rows = conn.execute(
                """
                SELECT * FROM transactions
                WHERE document_id = ? AND document_version = ?
                ORDER BY id ASC
                """,
                (document_id, version),
            ).fetchall()

        out: List[TransactionRecord] = []
        for r in rows:
            raw_fields = json.loads(r["raw_fields_json"]) if r["raw_fields_json"] else {}
            bbox = json.loads(r["source_bbox_json"]) if r["source_bbox_json"] else None
            keys = r.keys()
            norm_warns = (
                json.loads(r["normalization_warnings_json"])
                if ("normalization_warnings_json" in keys and r["normalization_warnings_json"])
                else []
            )
            out.append(
                TransactionRecord(
                    transaction_id=r["transaction_id"],
                    row_uid=(r["row_uid"] if "row_uid" in keys and r["row_uid"] else r["transaction_id"]),
                    sl_no=r["sl_no"] if "sl_no" in keys else None,
                    section=r["section"] if "section" in keys and r["section"] else "OTHER",
                    document_id=r["document_id"],
                    date=r["txn_date"],
                    description=r["description"],
                    account_code=r["account_code"] if "account_code" in keys else None,
                    account_code_prefix=r["account_code_prefix"] if "account_code_prefix" in keys else None,
                    reference=r["reference"],
                    debit=parse_decimal_strict(r["debit"], "debit") if r["debit"] is not None else None,
                    credit=parse_decimal_strict(r["credit"], "credit") if r["credit"] is not None else None,
                    amount=(
                        parse_decimal_strict(r["amount"], "amount")
                        if ("amount" in keys and r["amount"] is not None)
                        else None
                    ),
                    quantity=(
                        parse_decimal_strict(r["quantity"], "quantity")
                        if ("quantity" in keys and r["quantity"] is not None)
                        else None
                    ),
                    unit_rate=(
                        parse_decimal_strict(r["unit_rate"], "unit_rate")
                        if ("unit_rate" in keys and r["unit_rate"] is not None)
                        else None
                    ),
                    running_balance=(
                        parse_decimal_strict(r["running_balance"], "running_balance")
                        if r["running_balance"] is not None
                        else None
                    ),
                    raw_amount_text=r["raw_amount_text"] if "raw_amount_text" in keys else None,
                    is_blank_amount=bool(r["is_blank_amount"]) if "is_blank_amount" in keys else False,
                    is_subtotal_row=bool(r["is_subtotal_row"]) if "is_subtotal_row" in keys else False,
                    normalization_warnings=norm_warns,
                    currency=r["currency"],
                    source_page=r["source_page"],
                    source_bbox=bbox,
                    raw_extracted_text=r["raw_extracted_text"],
                    extraction_method=r["extraction_method"],
                    extraction_confidence=r["extraction_confidence"],
                    raw_fields=raw_fields,
                )
            )
        return out

    def query_transactions(
        self,
        document_id: str,
        direction: Optional[str] = None,  # "credit" | "debit"
        min_amount: Optional[Decimal] = None,
        max_amount: Optional[Decimal] = None,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        keyword: Optional[str] = None,
        reference: Optional[str] = None,
        version: Optional[int] = None,
    ) -> List[TransactionRecord]:
        """Controlled, Decimal-safe transaction filtering (no arbitrary SQL)."""
        txns = self.get_transactions(document_id, version=version)
        results: List[TransactionRecord] = []

        for t in txns:
            dr = t.debit if t.debit is not None else Decimal("0.00")
            cr = t.credit if t.credit is not None else Decimal("0.00")

            if direction == "debit" and dr <= Decimal("0.00"):
                continue
            if direction == "credit" and cr <= Decimal("0.00"):
                continue

            amt = dr if direction == "debit" else (cr if direction == "credit" else max(dr, cr))

            if min_amount is not None and amt < min_amount:
                continue
            if max_amount is not None and amt > max_amount:
                continue
            if start_date and t.date < start_date:
                continue
            if end_date and t.date > end_date:
                continue
            if keyword and keyword.lower() not in (t.description or "").lower():
                continue
            if reference and (t.reference or "").upper() != reference.strip().upper():
                continue

            results.append(t)
        return results

    def get_evidence(self, document_id: str, version: Optional[int] = None) -> List[Dict[str, Any]]:
        with self.db.connect() as conn:
            if version is None:
                row = conn.execute(
                    "SELECT current_version FROM documents WHERE document_id = ?",
                    (document_id,),
                ).fetchone()
                if row is None:
                    return []
                version = int(row["current_version"])
            rows = conn.execute(
                "SELECT * FROM extracted_evidence WHERE document_id = ? AND document_version = ?",
                (document_id, version),
            ).fetchall()
            return [dict(r) for r in rows]
