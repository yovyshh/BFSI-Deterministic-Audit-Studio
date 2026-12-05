"""Evidence and provenance schemas for full BFSI audit traceability."""

from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class EvidenceRecord(BaseModel):
    """Links any computed metric or audit finding back to exact source provenance."""

    evidence_id: str
    document_id: str
    document_version: int = 1
    transaction_id: Optional[str] = None
    page_number: Optional[int] = None
    bbox: Optional[List[float]] = None
    raw_extracted_text: Optional[str] = None
    raw_value: Optional[Any] = None
    normalized_value: Optional[Any] = None
    extraction_method: Optional[str] = None
    extraction_confidence: Optional[float] = None
    rule_id: Optional[str] = None
    rule_version: Optional[str] = None
    calculation_inputs: Dict[str, Any] = Field(default_factory=dict)
