"""
Evidence & Context Builder.

Assembles a strict, verified context bundle for AuditV4 (or MockLLM) containing
only retrieved database facts, deterministic findings, provenance references,
and explicit limitations.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from schemas.document import AuditStatus
from schemas.query import QueryPlan


class ContextBuilder:
    """Packages verified retrieved data and evidence for grounded answer generation."""

    @staticmethod
    def build(
        plan: QueryPlan,
        result_status: AuditStatus,
        source_documents: List[str],
        evidence_references: List[str],
        data: Dict[str, Any],
        limitations: Optional[List[str]] = None,
        is_hypothetical: bool = False,
        answer_status: str = "ANSWERED",
    ) -> Dict[str, Any]:
        return {
            "query_id": plan.query_id,
            "user_question": plan.user_question,
            "query_category": plan.category.value,
            "answer_status": answer_status,
            "result_status": result_status.value,
            "is_hypothetical": is_hypothetical,
            "source_documents": source_documents,
            "evidence_references": evidence_references,
            "limitations": list(limitations or []),
            "verified_data": data,
        }
