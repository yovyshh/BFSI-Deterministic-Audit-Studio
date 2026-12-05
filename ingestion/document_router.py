"""Document Router: classifies uploaded files by format before extraction."""

from __future__ import annotations

from enum import Enum
from pathlib import Path


class InputFormat(str, Enum):
    JSON = "json"
    CSV = "csv"
    PDF = "pdf"
    IMAGE = "image"
    UNSUPPORTED = "unsupported"


class DocumentRouter:
    """Routes incoming files to the appropriate deterministic or OCR extractor."""

    IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}

    @classmethod
    def route(cls, file_path: Path) -> InputFormat:
        ext = file_path.suffix.lower()
        if ext == ".json":
            return InputFormat.JSON
        if ext == ".csv":
            return InputFormat.CSV
        if ext == ".pdf":
            return InputFormat.PDF
        if ext in cls.IMAGE_EXTS:
            return InputFormat.IMAGE
        return InputFormat.UNSUPPORTED
