"""
Extraction Normalizer: converts raw extracted payloads (JSON, CSV, PDF, OCR)
into canonical FinancialDocument objects while preserving raw values and provenance.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from schemas.document import FinancialDocument


class ExtractionNormalizer:
    """Maps heterogeneous extractor outputs into the canonical FinancialDocument."""

    @staticmethod
    def normalize(
        raw_payload: Dict[str, Any],
        document_id: Optional[str] = None,
        extraction_method: str = "structured_json",
        source_filename: Optional[str] = None,
    ) -> FinancialDocument:
        return FinancialDocument.from_raw_dict(
            data=raw_payload,
            document_id=document_id,
            extraction_method=extraction_method,
            source_filename=source_filename,
        )
