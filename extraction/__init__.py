"""Document extraction adapters (JSON, CSV, PyMuPDF PDF, replaceable OCR)."""

from .ocr_interface import BaseOCRAdapter, OCRPageResult, NoOpOCRAdapter
from .pdf_extractor import PDFExtractor
from .table_extractor import TableExtractor
from .extraction_normalizer import ExtractionNormalizer

__all__ = [
    "BaseOCRAdapter",
    "OCRPageResult",
    "NoOpOCRAdapter",
    "PDFExtractor",
    "TableExtractor",
    "ExtractionNormalizer",
]
