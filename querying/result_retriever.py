"""
Result Retriever: fetches ONLY current (non-invalidated) precomputed summaries,
metrics, audit findings, and transactions from SQLite.
"""

from __future__ import annotations

from decimal import Decimal
from typing import Any, Dict, List, Optional

from schemas.document import ProcessingStatus
from schemas.money import parse_decimal_strict
from storage.audit_repository import AuditRepository
from storage.database import DatabaseManager
from storage.document_repository import DocumentRepository
from storage.financial_repository import FinancialRepository
from storage.transaction_repository import TransactionRepository


class ResultRetriever:
    """Safe read-only retriever over the SQLite Financial Knowledge Store."""

    def __init__(self, db: DatabaseManager) -> None:
        self.doc_repo = DocumentRepository(db)
        self.txn_repo = TransactionRepository(db)
        self.fin_repo = FinancialRepository(db)
        self.audit_repo = AuditRepository(db)

    def ensure_current_processed(self, document_id: str) -> Dict[str, Any]:
        doc = self.doc_repo.get_document(document_id)
        if doc is None:
            return {"available": False, "reason": f"Document '{document_id}' does not exist."}
        if doc.processing_status != ProcessingStatus.PROCESSED:
            return {
                "available": False,
                "reason": (
                    f"Document '{document_id}' (v{doc.version}) has status "
                    f"'{doc.processing_status.value}' and must be processed before querying."
                ),
            }
        run = self.audit_repo.get_current_audit_run(document_id)
        if run is None:
            return {
                "available": False,
                "reason": f"No current audit run found for '{document_id}'; results may have been invalidated.",
            }
        return {"available": True, "document": doc, "audit_run": run}

    def get_summary_bundle(self, document_id: str) -> Dict[str, Any]:
        check = self.ensure_current_processed(document_id)
        if not check["available"]:
            return check
        return {
            "available": True,
            "document": check["document"],
            "audit_run": check["audit_run"],
            "summary": self.fin_repo.get_current_summary(document_id),
            "metrics": self.fin_repo.get_current_metrics(document_id),
        }

    def get_audit_bundle(self, document_id: str, rule_id: Optional[str] = None) -> Dict[str, Any]:
        check = self.ensure_current_processed(document_id)
        if not check["available"]:
            return check
        return {
            "available": True,
            "document": check["document"],
            "audit_run": check["audit_run"],
            "findings": self.audit_repo.get_current_findings(document_id, rule_id=rule_id),
        }

    def get_filtered_transactions(self, document_id: str, filters: Dict[str, Any]) -> Dict[str, Any]:
        check = self.ensure_current_processed(document_id)
        if not check["available"]:
            return check

        min_amt: Optional[Decimal] = (
            parse_decimal_strict(filters["min_amount"], "min_amount")
            if filters.get("min_amount") is not None
            else None
        )
        max_amt: Optional[Decimal] = (
            parse_decimal_strict(filters["max_amount"], "max_amount")
            if filters.get("max_amount") is not None
            else None
        )
        txns = self.txn_repo.query_transactions(
            document_id=document_id,
            direction=filters.get("direction"),
            min_amount=min_amt,
            max_amount=max_amt,
            start_date=filters.get("start_date"),
            end_date=filters.get("end_date"),
            keyword=filters.get("keyword"),
            reference=filters.get("reference"),
        )
        if filters.get("transaction_id"):
            tid = str(filters["transaction_id"]).strip().upper()
            txns = [t for t in txns if t.transaction_id.upper() == tid]

        return {
            "available": True,
            "document": check["document"],
            "audit_run": check["audit_run"],
            "transactions": [t.model_dump(mode="json") for t in txns],
            "count": len(txns),
        }
