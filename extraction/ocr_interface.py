"""
Replaceable OCR Adapter Interface.

Keeps OCR completely decoupled from the deterministic financial engine.
Future adapters (PaddleOCR, Docling Parse, RapidOCR, Azure Document Intelligence)
implement BaseOCRAdapter and emit OCRPageResult objects with provenance.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List


@dataclass
class OCRPageResult:
    page_number: int
    raw_text: str
    lines: List[Dict[str, Any]] = field(default_factory=list)
    mean_confidence: float = 0.0
    engine_name: str = "unknown_ocr"


class BaseOCRAdapter(ABC):
    """Abstract interface for pluggable OCR engines."""

    engine_name: str = "abstract_ocr"

    @abstractmethod
    def extract_pages(self, file_path: Path) -> List[OCRPageResult]:
        raise NotImplementedError


class NoOpOCRAdapter(BaseOCRAdapter):
    """
    Default placeholder adapter used when no OCR backend is configured.
    Flags scanned PDFs / images cleanly without requiring heavy OCR dependencies.
    """

    engine_name = "noop_ocr_placeholder"

    def extract_pages(self, file_path: Path) -> List[OCRPageResult]:
        return [
            OCRPageResult(
                page_number=1,
                raw_text="",
                lines=[],
                mean_confidence=0.0,
                engine_name=self.engine_name,
            )
        ]
