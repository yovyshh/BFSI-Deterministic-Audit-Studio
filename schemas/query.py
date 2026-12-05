"""Query routing, on-demand calculation, and evidence-grounded answer schemas."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

from .document import AuditStatus


class QueryCategory(str, Enum):
    SUMMARY_RETRIEVAL = "SUMMARY_RETRIEVAL"
    TRANSACTION_RETRIEVAL = "TRANSACTION_RETRIEVAL"
    FILTERED_TRANSACTION_QUERY = "FILTERED_TRANSACTION_QUERY"
    AUDIT_RESULT_RETRIEVAL = "AUDIT_RESULT_RETRIEVAL"
    ON_DEMAND_CALCULATION = "ON_DEMAND_CALCULATION"
    DOCUMENT_COMPARISON = "DOCUMENT_COMPARISON"
    ADDITIONAL_AUDIT = "ADDITIONAL_AUDIT"
    CLARIFICATION_REQUIRED = "CLARIFICATION_REQUIRED"
    UNSUPPORTED_QUERY = "UNSUPPORTED_QUERY"


class QueryPlan(BaseModel):
    """Validated structured execution plan derived from a user question."""

    query_id: str
    user_question: str
    category: QueryCategory
    document_id: Optional[str] = None
    comparison_document_id: Optional[str] = None
    metric_key: Optional[str] = None
    rule_id: Optional[str] = None
    filters: Dict[str, Any] = Field(default_factory=dict)
    calculation_spec: Dict[str, Any] = Field(default_factory=dict)
    clarification_prompt: Optional[str] = None
    unsupported_reason: Optional[str] = None


class OnDemandCalculationRecord(BaseModel):
    """Audit-trailed record of a controlled on-demand or hypothetical calculation."""

    request_id: str
    document_ids: List[str]
    selected_transaction_ids: List[str] = Field(default_factory=list)
    is_hypothetical: bool = True
    operation: str
    formula: str
    input_values: Dict[str, Any] = Field(default_factory=dict)
    output_values: Dict[str, Any] = Field(default_factory=dict)
    evidence_references: List[str] = Field(default_factory=list)
    limitations: List[str] = Field(default_factory=list)
    executed_at_utc: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


class GroundedAnswer(BaseModel):
    """Strict evidence-grounded answer contract returned by AuditV4 / MockLLM."""

    answer: str
    answer_status: str  # ANSWERED | CLARIFICATION_REQUIRED | UNSUPPORTED | UNAVAILABLE
    result_status: AuditStatus
    source_documents: List[str] = Field(default_factory=list)
    evidence_references: List[str] = Field(default_factory=list)
    limitations: List[str] = Field(default_factory=list)
    is_hypothetical: bool = False
    query_category: Optional[QueryCategory] = None
    grounded_data: Dict[str, Any] = Field(default_factory=dict)
