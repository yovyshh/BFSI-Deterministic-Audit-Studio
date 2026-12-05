"""
Ministral 3 AuditV4 Integration Adapter.

Provides a runtime-agnostic bridge between the Compute-First Financial Knowledge
Store / QueryRouter and Ministral 3 AuditV4 (or any custom callable backend).

Guardrails enforced by this adapter:
  - AuditV4 receives ONLY pre-verified retrieved financial context, evidence refs,
    and explicit limitations.
  - AuditV4 NEVER computes totals independently, alters deterministic findings,
    or fabricates evidence references.
  - Defaults to MockLLMAdapter when no external model callable is supplied, so
    the entire engine runs 100% standalone without a running LLM.
"""

from __future__ import annotations

import json
from typing import Any, Callable, Dict, Optional

from config import DEFAULT_DB_PATH
from querying.query_router import QueryRouter
from schemas.document import AuditStatus
from schemas.query import GroundedAnswer, QueryCategory
from storage.database import DatabaseManager
from .mock_llm import BaseLLMAdapter, MockLLMAdapter

AUDITV4_SYSTEM_PROMPT = (
    "You are AuditV4, a BFSI financial audit explanation assistant. "
    "You MUST ground every statement strictly in the supplied VERIFIED_CONTEXT JSON. "
    "NEVER perform independent arithmetic, NEVER invent or alter financial figures, "
    "NEVER declare REVIEW/uncertain data as PASS, and ALWAYS cite the exact "
    "source_documents, evidence_references, and limitations provided."
)


class AuditV4Adapter(BaseLLMAdapter):
    """
    Model-agnostic adapter for Ministral 3 AuditV4.

    Pass any `model_callable(system_prompt: str, user_prompt: str) -> str`
    (wrapping llama.cpp, vLLM, HuggingFace transformers, or a local HTTP server).
    If `model_callable` is None, falls back cleanly to MockLLMAdapter.
    """

    def __init__(
        self,
        model_callable: Optional[Callable[[str, str], str]] = None,
    ) -> None:
        self.model_callable = model_callable
        self._mock = MockLLMAdapter()

    @staticmethod
    def build_model_prompt(context_bundle: Dict[str, Any]) -> str:
        return (
            f"USER_QUESTION:\n{context_bundle.get('user_question')}\n\n"
            f"VERIFIED_CONTEXT (DO NOT ALTER FIGURES OR STATUSES):\n"
            f"{json.dumps(context_bundle, indent=2, default=str)}\n\n"
            "Explain the answer clearly and concisely using ONLY the verified figures above."
        )

    def generate_grounded_answer(self, context_bundle: Dict[str, Any]) -> GroundedAnswer:
        if self.model_callable is None:
            return self._mock.generate_grounded_answer(context_bundle)

        user_prompt = self.build_model_prompt(context_bundle)
        raw_explanation = self.model_callable(AUDITV4_SYSTEM_PROMPT, user_prompt).strip()
        if not raw_explanation:
            return self._mock.generate_grounded_answer(context_bundle)

        # Enforce deterministic metadata contract (LLM cannot override status or evidence refs)
        return GroundedAnswer(
            answer=raw_explanation,
            answer_status=context_bundle["answer_status"],
            result_status=AuditStatus(context_bundle["result_status"]),
            source_documents=list(context_bundle.get("source_documents") or []),
            evidence_references=list(context_bundle.get("evidence_references") or []),
            limitations=list(context_bundle.get("limitations") or []),
            is_hypothetical=bool(context_bundle.get("is_hypothetical", False)),
            query_category=QueryCategory(context_bundle["query_category"]),
            grounded_data=context_bundle.get("verified_data") or {},
        )


def answer_question(
    document_id: Optional[str],
    user_question: str,
    db: Optional[DatabaseManager] = None,
    llm_adapter: Optional[BaseLLMAdapter] = None,
    comparison_document_id: Optional[str] = None,
) -> GroundedAnswer:
    """
    Primary Stage-B integration entry point:
      Question -> QueryRouter (retrieve precomputed / run controlled calc)
               -> ContextBuilder -> AuditV4 / MockLLM -> GroundedAnswer.
    """
    database = db or DatabaseManager(DEFAULT_DB_PATH)
    adapter = llm_adapter or AuditV4Adapter()
    router = QueryRouter(database)
    context_bundle = router.route_and_retrieve(
        user_question=user_question,
        document_id=document_id,
        comparison_document_id=comparison_document_id,
    )
    return adapter.generate_grounded_answer(context_bundle)
