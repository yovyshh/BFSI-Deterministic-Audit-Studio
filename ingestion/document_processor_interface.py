"""Abstract interface for pluggable document processors."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional

from schemas.document import FinancialDocument


class BaseDocumentProcessor(ABC):
    """Contract for ingesting a file into a canonical FinancialDocument."""

    @abstractmethod
    def process_file(
        self,
        file_path: Path,
        document_id: Optional[str] = None,
    ) -> FinancialDocument:
        raise NotImplementedError
