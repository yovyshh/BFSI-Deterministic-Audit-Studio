"""
Document Ingestion Service.

Accepts JSON, CSV, Digital/Scanned PDF, and Image inputs (or in-memory dicts),
normalizes them into FinancialDocument, validates extraction/data quality, and
persists the versioned document, transactions, and evidence to SQLite.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

from extraction.extraction_normalizer import ExtractionNormalizer
from extraction.ocr_interface import BaseOCRAdapter, NoOpOCRAdapter
from extraction.pdf_extractor import PDFExtractor
from extraction.table_extractor import TableExtractor
from schemas.document import FinancialDocument
from storage.database import DatabaseManager
from storage.document_repository import DocumentRepository
from storage.transaction_repository import TransactionRepository
from validation.financial_validator import FinancialValidator
from .document_processor_interface import BaseDocumentProcessor
from .document_router import DocumentRouter, InputFormat


class DocumentIngestionService(BaseDocumentProcessor):
    """End-to-end document ingestion and versioned persistence service."""

    def __init__(
        self,
        db: DatabaseManager,
        ocr_adapter: Optional[BaseOCRAdapter] = None,
        min_confidence: float = 0.85,
    ) -> None:
        self.db = db
        self.ocr_adapter = ocr_adapter or NoOpOCRAdapter()
        self.pdf_extractor = PDFExtractor(ocr_adapter=self.ocr_adapter)
        self.doc_repo = DocumentRepository(db)
        self.txn_repo = TransactionRepository(db)
        self.min_confidence = min_confidence

    def process_file(
        self,
        file_path: Path,
        document_id: Optional[str] = None,
    ) -> FinancialDocument:
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Document file not found: {path}")

        fmt = DocumentRouter.route(path)
        if fmt == InputFormat.JSON:
            with path.open("r", encoding="utf-8") as fh:
                raw_payload = json.load(fh)
            if not isinstance(raw_payload, dict):
                raise ValueError(f"Expected JSON object in {path}, got {type(raw_payload).__name__}")
            method = raw_payload.get("extraction_method") or "structured_json"
        elif fmt == InputFormat.CSV:
            raw_payload = TableExtractor.extract_csv(path, document_id=document_id)
            method = "structured_csv"
        elif fmt == InputFormat.PDF:
            raw_payload = self.pdf_extractor.extract(path, document_id=document_id)
            method = raw_payload.get("extraction_method", "pymupdf_digital_pdf")
            if not raw_payload.get("transactions") and hasattr(self.ocr_adapter, "extract_structured_document"):
                structured_pdf = self.ocr_adapter.extract_structured_document(path, document_id=document_id)
                if isinstance(structured_pdf, dict) and structured_pdf.get("transactions"):
                    raw_payload = structured_pdf
                    method = raw_payload.get("extraction_method") or f"pdf:{self.ocr_adapter.engine_name}"
        elif fmt == InputFormat.IMAGE:
            structured = None
            if hasattr(self.ocr_adapter, "extract_structured_document"):
                structured = self.ocr_adapter.extract_structured_document(path, document_id=document_id)

            if isinstance(structured, dict) and structured.get("transactions"):
                raw_payload = structured
                method = raw_payload.get("extraction_method") or f"image:{self.ocr_adapter.engine_name}"
            else:
                ocr_pages = self.ocr_adapter.extract_pages(path)
                lines = []
                for p in ocr_pages:
                    for ln in p.lines:
                        lines.append(
                            {
                                "page": p.page_number,
                                "text": ln.get("text", ""),
                                "bbox": ln.get("bbox"),
                                "confidence": ln.get("confidence", p.mean_confidence),
                            }
                        )
                raw_payload = PDFExtractor._build_payload_from_lines(
                    doc_id=document_id or path.stem.upper(),
                    full_text="\n".join(p.raw_text for p in ocr_pages),
                    line_records=lines,
                    extraction_method=f"image:{self.ocr_adapter.engine_name}",
                    source_filename=path.name,
                )
                method = raw_payload["extraction_method"]
        elif fmt == InputFormat.TEXT:
            from extraction.docling_adapter import DoclingOCRAdapter

            raw_text = path.read_text(encoding="utf-8", errors="replace")
            doc_key = document_id or path.stem.upper()
            parsed_md = DoclingOCRAdapter._parse_markdown_deterministic(
                md_text=raw_text,
                doc_id=doc_key,
                source_filename=path.name,
                engine_name="markdown_text",
            )
            if isinstance(parsed_md, dict) and parsed_md.get("transactions"):
                raw_payload = parsed_md
                method = parsed_md.get("extraction_method", "docling:markdown_text")
            else:
                line_records = [
                    {"page": 1, "text": ln.strip(), "bbox": None, "confidence": 0.95}
                    for ln in raw_text.splitlines()
                    if ln.strip()
                ]
                raw_payload = PDFExtractor._build_payload_from_lines(
                    doc_id=doc_key,
                    full_text=raw_text,
                    line_records=line_records,
                    extraction_method="text:deterministic_lines",
                    source_filename=path.name,
                )
                method = raw_payload["extraction_method"]
        else:
            raise ValueError(f"Unsupported document format: '{path.suffix}'")

        return self.ingest_dict(
            raw_payload=raw_payload,
            document_id=document_id,
            extraction_method=method,
            source_filename=path.name,
        )

    def ingest_dict(
        self,
        raw_payload: Dict[str, Any],
        document_id: Optional[str] = None,
        extraction_method: str = "structured_json",
        source_filename: Optional[str] = None,
        invalidation_reason: Optional[str] = None,
    ) -> FinancialDocument:
        """Normalize, validate initial quality, and persist document + transactions."""
        doc = ExtractionNormalizer.normalize(
            raw_payload=raw_payload,
            document_id=document_id,
            extraction_method=extraction_method,
            source_filename=source_filename,
        )
        # Promote printed "Grand Total" / "Total" subtotal rows to reported_total_* if missing
        for t in doc.transactions:
            if not t.is_subtotal_row:
                continue
            dl = (t.description or "").strip().lower()
            if not ("grand total" in dl or dl in {"total", "total expenditure", "total income", "printed total"}):
                continue
            val = t.amount if t.amount is not None else (t.debit if t.debit and t.debit > 0 else t.credit)
            if val is None or val <= 0:
                continue
            sec = (t.section or "").upper()
            if sec in {"EXPENDITURE", "DEBIT", "PAYMENT"} and doc.reported_total_debits is None:
                doc.reported_total_debits = val
            elif sec in {"INCOME", "CREDIT", "RECEIPT"} and doc.reported_total_credits is None:
                doc.reported_total_credits = val

        # Evaluate extraction & data quality without mutating any values
        val_bundle = FinancialValidator.run_all_validations(doc, min_confidence=self.min_confidence)
        doc.extraction_status = val_bundle.extraction_status
        doc.data_quality_status = val_bundle.data_quality_status

        # Save version (automatically invalidates stale runs if updating an existing document)
        saved_doc = self.doc_repo.save_document_version(doc, invalidation_reason=invalidation_reason)
        self.txn_repo.save_transactions_and_evidence(saved_doc)
        return saved_doc
