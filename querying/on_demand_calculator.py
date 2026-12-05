"""
Controlled On-Demand Deterministic Calculator.

Executes explicit, validated Decimal calculations when a user asks a question
not covered by precomputed summaries (e.g., what-if transaction exclusion,
date-range totals, filtered sums).

CRITICAL RULES:
  - Always uses Python Decimal (never float).
  - Clearly marks hypothetical what-if calculations (`is_hypothetical = True`).
  - NEVER modifies the stored official reconciliation or audit findings.
  - Logs every execution to SQLite for full audit traceability.
"""

from __future__ import annotations

import uuid
from decimal import Decimal
from typing import Any, Dict, List, Optional

from config import ZERO_DECIMAL
from schemas.money import format_money
from schemas.query import OnDemandCalculationRecord
from storage.audit_repository import AuditRepository
from storage.database import DatabaseManager
from storage.document_repository import DocumentRepository
from storage.transaction_repository import TransactionRepository


class OnDemandCalculator:
    """Executes safe, auditable on-demand Decimal financial calculations."""

    def __init__(self, db: DatabaseManager) -> None:
        self.doc_repo = DocumentRepository(db)
        self.txn_repo = TransactionRepository(db)
        self.audit_repo = AuditRepository(db)

    def exclude_transactions_closing_balance(
        self,
        document_id: str,
        exclude_transaction_ids: List[str],
        user_question: str = "",
    ) -> OnDemandCalculationRecord:
        """
        Hypothetical what-if calculation: recompute closing balance excluding
        specified transaction IDs without altering the official audit record.
        """
        doc = self.doc_repo.get_document(document_id)
        if doc is None:
            raise KeyError(f"Document '{document_id}' not found.")

        txns = self.txn_repo.get_transactions(document_id)
        exclude_set = {tid.strip().upper() for tid in exclude_transaction_ids}

        found_excluded = [t for t in txns if t.transaction_id.upper() in exclude_set]
        included = [t for t in txns if t.transaction_id.upper() not in exclude_set]

        total_credits = ZERO_DECIMAL
        total_debits = ZERO_DECIMAL
        for t in included:
            if t.credit is not None:
                total_credits += t.credit
            if t.debit is not None:
                total_debits += t.debit

        limitations: List[str] = []
        if not found_excluded:
            limitations.append(
                f"None of the requested transaction IDs ({', '.join(exclude_transaction_ids)}) "
                f"were found in '{document_id}'."
            )

        hypothetical_closing: Optional[Decimal] = None
        if doc.opening_balance is not None:
            hypothetical_closing = doc.opening_balance + total_credits - total_debits
        else:
            limitations.append("Opening balance is missing; hypothetical closing balance cannot be computed.")

        rec = OnDemandCalculationRecord(
            request_id=f"CALC-{uuid.uuid4().hex[:8]}",
            document_ids=[document_id],
            selected_transaction_ids=[t.transaction_id for t in included],
            is_hypothetical=True,
            operation="exclude_transaction_closing_balance",
            formula="opening_balance + SUM(included.credit) - SUM(included.debit)",
            input_values={
                "opening_balance": format_money(doc.opening_balance, doc.currency),
                "excluded_transaction_ids": [t.transaction_id for t in found_excluded],
                "requested_exclusions": exclude_transaction_ids,
                "included_count": len(included),
            },
            output_values={
                "currency": doc.currency,
                "hypothetical_total_credits": format_money(total_credits, doc.currency),
                "hypothetical_total_debits": format_money(total_debits, doc.currency),
                "hypothetical_closing_balance": format_money(hypothetical_closing, doc.currency),
                "official_reported_closing_balance": format_money(doc.reported_closing_balance, doc.currency),
            },
            evidence_references=[f"{document_id}:{t.transaction_id}" for t in found_excluded],
            limitations=limitations,
        )
        self.audit_repo.log_on_demand_record(rec, user_question=user_question)
        return rec

    def date_range_sum(
        self,
        document_id: str,
        start_date: str,
        end_date: str,
        direction: Optional[str] = None,
        user_question: str = "",
    ) -> OnDemandCalculationRecord:
        """Compute exact Decimal totals for transactions within [start_date, end_date]."""
        doc = self.doc_repo.get_document(document_id)
        if doc is None:
            raise KeyError(f"Document '{document_id}' not found.")

        filtered = self.txn_repo.query_transactions(
            document_id=document_id,
            direction=direction,
            start_date=start_date,
            end_date=end_date,
        )

        total_credits = ZERO_DECIMAL
        total_debits = ZERO_DECIMAL
        for t in filtered:
            if t.credit is not None:
                total_credits += t.credit
            if t.debit is not None:
                total_debits += t.debit

        rec = OnDemandCalculationRecord(
            request_id=f"CALC-{uuid.uuid4().hex[:8]}",
            document_ids=[document_id],
            selected_transaction_ids=[t.transaction_id for t in filtered],
            is_hypothetical=False,
            operation="date_range_sum",
            formula=f"SUM(transactions where {start_date} <= date <= {end_date})",
            input_values={
                "start_date": start_date,
                "end_date": end_date,
                "direction": direction or "all",
                "matched_count": len(filtered),
            },
            output_values={
                "currency": doc.currency,
                "total_credits": format_money(total_credits, doc.currency),
                "total_debits": format_money(total_debits, doc.currency),
                "net_movement": format_money(total_credits - total_debits, doc.currency),
                "matched_transaction_count": len(filtered),
            },
            evidence_references=[f"{document_id}:{t.transaction_id}" for t in filtered],
            limitations=[],
        )
        self.audit_repo.log_on_demand_record(rec, user_question=user_question)
        return rec
