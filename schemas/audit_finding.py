"""Audit rule metadata, finding, and audit run schemas."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

from .document import AuditStatus, DataQualityStatus, ExtractionStatus


class RuleMetadata(BaseModel):
    rule_id: str
    rule_name: str
    category: str
    version: str = "1.0"
    severity: str = "high"
    execution: str = "deterministic"
    description: str = ""


class AuditFinding(BaseModel):
    finding_id: str
    audit_run_id: str
    document_id: str
    document_version: int
    rule_id: str
    rule_name: str
    rule_version: str
    category: str
    severity: str
    status: AuditStatus
    reason_code: str
    summary: str
    expected_value: Optional[Any] = None
    actual_value: Optional[Any] = None
    variance: Optional[Any] = None
    calculation_inputs: Dict[str, Any] = Field(default_factory=dict)
    calculated_values: Dict[str, Any] = Field(default_factory=dict)
    evidence_refs: List[Dict[str, Any]] = Field(default_factory=list)
    limitations: List[str] = Field(default_factory=list)
    execution_time_ms: float = 0.0


class AuditRunSummary(BaseModel):
    audit_run_id: str
    document_id: str
    document_version: int
    profile_name: str
    engine_version: str
    extraction_status: ExtractionStatus
    data_quality_status: DataQualityStatus
    overall_audit_status: AuditStatus
    is_current: bool = True
    findings_count: int = 0
    status_counts: Dict[str, int] = Field(default_factory=dict)
    confirmed_failures: List[Dict[str, Any]] = Field(default_factory=list)
    review_items: List[Dict[str, Any]] = Field(default_factory=list)
    created_at_utc: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
