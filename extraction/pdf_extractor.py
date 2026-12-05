"""
PyMuPDF Digital PDF Extractor.

Uses PyMuPDF (fitz) when installed to extract exact digital text, page numbers,
and line bounding boxes from digital PDFs. Gracefully detects scanned PDFs
(low text density) and delegates them to the configured BaseOCRAdapter.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from .ocr_interface import BaseOCRAdapter, NoOpOCRAdapter
from .table_extractor import TableExtractor


class PDFExtractor:
    """Extracts text and structured transaction lines from digital or scanned PDFs."""

    def __init__(self, ocr_adapter: Optional[BaseOCRAdapter] = None) -> None:
        self.ocr_adapter = ocr_adapter or NoOpOCRAdapter()

    @staticmethod
    def _has_pymupdf() -> bool:
        try:
            import pymupdf  # noqa: F401
            return True
        except ImportError:
            return False

    def extract(self, pdf_path: Path, document_id: Optional[str] = None) -> Dict[str, Any]:
        doc_id = document_id or pdf_path.stem.upper()
        if not self._has_pymupdf():
            return {
                "document_id": doc_id,
                "statement_id": doc_id,
                "document_type": "bank_statement",
                "account_reference": "",
                "currency": "INR",
                "extraction_method": "pymupdf_unavailable",
                "transactions": [],
                "metadata": {"error": "PyMuPDF (pymupdf) is not installed."},
            }

        import pymupdf

        pages_text: List[str] = []
        line_records: List[Dict[str, Any]] = []
        total_chars = 0

        with pymupdf.open(str(pdf_path)) as doc:
            for page_idx, page in enumerate(doc, start=1):
                txt = page.get_text("text") or ""
                total_chars += len(txt.strip())
                pages_text.append(txt)
                # Capture word/line blocks with exact bounding boxes
                blocks = page.get_text("dict").get("blocks", [])
                for blk in blocks:
                    for line in blk.get("lines", []):
                        line_txt = " ".join(
                            span.get("text", "").strip()
                            for span in line.get("spans", [])
                            if span.get("text", "").strip()
                        ).strip()
                        if line_txt:
                            bbox = [round(float(c), 2) for c in line.get("bbox", [0, 0, 0, 0])]
                            line_records.append(
                                {
                                    "page": page_idx,
                                    "text": line_txt,
                                    "bbox": bbox,
                                    "confidence": 1.0,
                                }
                            )

        # If PDF has almost no digital text, treat as scanned PDF -> OCR adapter
        if total_chars < 25:
            ocr_pages = self.ocr_adapter.extract_pages(pdf_path)
            combined_text = "\n".join(p.raw_text for p in ocr_pages)
            ocr_lines: List[Dict[str, Any]] = []
            for p in ocr_pages:
                for ln in p.lines:
                    ocr_lines.append(
                        {
                            "page": p.page_number,
                            "text": ln.get("text", ""),
                            "bbox": ln.get("bbox"),
                            "confidence": ln.get("confidence", p.mean_confidence),
                        }
                    )
            return self._build_payload_from_lines(
                doc_id=doc_id,
                full_text=combined_text,
                line_records=ocr_lines,
                extraction_method=f"scanned_pdf:{self.ocr_adapter.engine_name}",
                source_filename=pdf_path.name,
            )

        return self._build_payload_from_lines(
            doc_id=doc_id,
            full_text="\n".join(pages_text),
            line_records=line_records,
            extraction_method="pymupdf_digital_pdf",
            source_filename=pdf_path.name,
        )

    @staticmethod
    def _build_payload_from_lines(
        doc_id: str,
        full_text: str,
        line_records: List[Dict[str, Any]],
        extraction_method: str,
        source_filename: str,
    ) -> Dict[str, Any]:
        # Extract statement metadata using conservative regexes (never invent values)
        def _match(pattern: str) -> Optional[str]:
            m = re.search(pattern, full_text, flags=re.IGNORECASE)
            return m.group(1).strip() if m else None

        account_ref = _match(r"Account\s*(?:No\.?|Number|Reference)[:\s]+([A-Z0-9X\-]+)") or ""
        currency = (_match(r"Currency[:\s]+([A-Z]{3})") or "INR").upper()
        opening = _match(r"Opening\s+Balance[:\s]+(?:INR|USD|EUR|GBP|Rs\.?|₹)?\s*([\d,]+\.\d{2})")
        closing = _match(r"(?:Reported\s+)?Closing\s+Balance[:\s]+(?:INR|USD|EUR|GBP|Rs\.?|₹)?\s*([\d,]+\.\d{2})")
        rep_credits = _match(r"(?:Reported\s+)?Total\s+(?:Credits|Deposits)[:\s]+(?:INR|USD|EUR|GBP|Rs\.?|₹)?\s*([\d,]+\.\d{2})")
        rep_debits = _match(r"(?:Reported\s+)?Total\s+(?:Debits|Withdrawals)[:\s]+(?:INR|USD|EUR|GBP|Rs\.?|₹)?\s*([\d,]+\.\d{2})")

        txns = TableExtractor.parse_transaction_lines(
            line_records=line_records,
            document_id=doc_id,
            currency=currency,
            extraction_method=extraction_method,
        )

        return {
            "document_id": doc_id,
            "statement_id": doc_id,
            "document_type": "bank_statement",
            "account_reference": account_ref,
            "currency": currency,
            "opening_balance": opening.replace(",", "") if opening else None,
            "reported_closing_balance": closing.replace(",", "") if closing else None,
            "reported_total_credits": rep_credits.replace(",", "") if rep_credits else None,
            "reported_total_debits": rep_debits.replace(",", "") if rep_debits else None,
            "extraction_method": extraction_method,
            "source_filename": source_filename,
            "transactions": txns,
        }
