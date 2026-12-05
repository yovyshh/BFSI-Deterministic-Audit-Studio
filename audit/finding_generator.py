"""
Finding Generator & Overall Audit Status Aggregator.

Preserves strict separation between:
  - ExtractionStatus (ACCEPTABLE | AMBIGUOUS | INVALID)
  - DataQualityStatus (COMPLETE | INCOMPLETE | REQUIRES_REVIEW)
  - AuditStatus (PASS | FAIL | REVIEW | NOT_RUN)

Overall precedence:
  1. REVIEW if any rule returns REVIEW OR extraction/data quality is uncertain.
  2. FAIL   if any rule returns FAIL.
  3. PASS   if at least one rule executed and passed with zero failures/reviews.
  4. NOT_RUN if all selected rules were NOT_RUN.

Confirmed failures are always preserved in `confirmed_failures` even when
overall_audit_status is REVIEW.
"""

from __future__ import annotations

from typing import Dict, List

from config import ENGINE_VERSION
from schemas.audit_finding import AuditFinding, AuditRunSummary
from schemas.document import AuditStatus, DataQualityStatus, ExtractionStatus, FinancialDocument
from validation.input_validator import ValidationBundle


class FindingGenerator:
    """Aggregates deterministic rule findings into an AuditRunSummary."""

    @staticmethod
    def summarize_run(
        audit_run_id: str,
        doc: FinancialDocument,
        profile_name: str,
        val_bundle: ValidationBundle,
        findings: List[AuditFinding],
    ) -> AuditRunSummary:
        counts: Dict[str, int] = {
            AuditStatus.PASS.value: 0,
            AuditStatus.FAIL.value: 0,
            AuditStatus.REVIEW.value: 0,
            AuditStatus.NOT_RUN.value: 0,
        }
        confirmed_failures = []
        review_items = []

        for f in findings:
            counts[f.status.value] = counts.get(f.status.value, 0) + 1
            if f.status == AuditStatus.FAIL:
                confirmed_failures.append(
                    {
                        "rule_id": f.rule_id,
                        "rule_name": f.rule_name,
                        "reason_code": f.reason_code,
                        "summary": f.summary,
                        "expected_value": f.expected_value,
                        "actual_value": f.actual_value,
                        "variance": f.variance,
                    }
                )
            elif f.status == AuditStatus.REVIEW:
                review_items.append(
                    {
                        "rule_id": f.rule_id,
                        "rule_name": f.rule_name,
                        "reason_code": f.reason_code,
                        "summary": f.summary,
                        "limitations": f.limitations,
                    }
                )

        uncertain_inputs = (
            val_bundle.extraction_status != ExtractionStatus.ACCEPTABLE
            or val_bundle.data_quality_status != DataQualityStatus.COMPLETE
        )

        if counts[AuditStatus.REVIEW.value] > 0 or uncertain_inputs:
            overall = AuditStatus.REVIEW
        elif counts[AuditStatus.FAIL.value] > 0:
            overall = AuditStatus.FAIL
        elif counts[AuditStatus.PASS.value] > 0:
            overall = AuditStatus.PASS
        else:
            overall = AuditStatus.NOT_RUN

        return AuditRunSummary(
            audit_run_id=audit_run_id,
            document_id=doc.document_id,
            document_version=doc.version,
            profile_name=profile_name,
            engine_version=ENGINE_VERSION,
            extraction_status=val_bundle.extraction_status,
            data_quality_status=val_bundle.data_quality_status,
            overall_audit_status=overall,
            is_current=True,
            findings_count=len(findings),
            status_counts=counts,
            confirmed_failures=confirmed_failures,
            review_items=review_items,
        )
