"""
Structured Table Extractor for CSV exports and extracted PDF/OCR text lines.
Preserves raw text and never silently alters extracted figures.
"""

from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from schemas.normalizer import normalize_numeric_string

_DASH_TOKENS = {"-", "—", "–", "--", "nil", "NIL"}

# Matches standard pipe- or whitespace-separated bank lines starting with YYYY-MM-DD
LINE_TXN_RE = re.compile(
    r"^(?P<date>\d{4}-\d{2}-\d{2})\s*[|\t ]+\s*"
    r"(?P<ref>[A-Z0-9_\-/]+)\s*[|\t ]+\s*"
    r"(?P<desc>.+?)\s*[|\t ]+\s*"
    r"(?P<debit>(?:[₹$€£]\s*)?[\d,]+\.\d{2}|[-—–])\s*[|\t ]+\s*"
    r"(?P<credit>(?:[₹$€£]\s*)?[\d,]+\.\d{2}|[-—–])\s*[|\t ]+\s*"
    r"(?P<balance>(?:[₹$€£]\s*)?[\d,]+\.\d{2})$"
)


def _norm_line_amount(token: str) -> str:
    stripped = token.strip()
    if stripped in _DASH_TOKENS:
        return "0.00"
    cleaned, _ = normalize_numeric_string(stripped)
    return cleaned


class TableExtractor:
    """Extracts canonical transaction dictionaries from CSV files or text lines."""

    @staticmethod
    def extract_csv(csv_path: Path, document_id: Optional[str] = None) -> Dict[str, Any]:
        doc_id = document_id or csv_path.stem.upper()
        txns: List[Dict[str, Any]] = []
        currency = "INR"
        account_ref = ""
        opening_bal: Optional[str] = None
        closing_bal: Optional[str] = None

        with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh)
            for idx, row in enumerate(reader, start=1):
                norm_row = {str(k).strip().lower(): (v.strip() if isinstance(v, str) else v) for k, v in row.items() if k}

                if not account_ref and norm_row.get("account_reference"):
                    account_ref = norm_row["account_reference"]
                if norm_row.get("currency"):
                    currency = norm_row["currency"].upper()
                if opening_bal is None and norm_row.get("opening_balance"):
                    opening_bal = norm_row["opening_balance"]
                if norm_row.get("reported_closing_balance"):
                    closing_bal = norm_row["reported_closing_balance"]

                raw_line = " | ".join(f"{k}={v}" for k, v in norm_row.items() if v not in (None, ""))
                txns.append(
                    {
                        "transaction_id": norm_row.get("transaction_id") or f"CSV_{idx:04d}",
                        "document_id": doc_id,
                        "date": norm_row.get("date", ""),
                        "description": norm_row.get("description", ""),
                        "reference": norm_row.get("reference") or None,
                        "debit": norm_row.get("debit") if norm_row.get("debit") != "" else None,
                        "credit": norm_row.get("credit") if norm_row.get("credit") != "" else None,
                        "running_balance": (
                            norm_row.get("running_balance")
                            if norm_row.get("running_balance") not in (None, "")
                            else None
                        ),
                        "currency": (norm_row.get("currency") or currency).upper(),
                        "source_page": 1,
                        "source_bbox": None,
                        "raw_extracted_text": raw_line,
                        "extraction_method": "structured_csv",
                        "extraction_confidence": 1.0,
                    }
                )

        return {
            "document_id": doc_id,
            "statement_id": doc_id,
            "document_type": "bank_statement",
            "account_reference": account_ref or "CSV_IMPORT",
            "currency": currency,
            "opening_balance": opening_bal,
            "reported_closing_balance": closing_bal,
            "extraction_method": "structured_csv",
            "source_filename": csv_path.name,
            "transactions": txns,
        }

    @staticmethod
    def parse_transaction_lines(
        line_records: List[Dict[str, Any]],
        document_id: str,
        currency: str,
        extraction_method: str,
    ) -> List[Dict[str, Any]]:
        txns: List[Dict[str, Any]] = []
        seq = 1
        for rec in line_records:
            text = (rec.get("text") or "").strip()
            m = LINE_TXN_RE.match(text)
            if not m:
                continue
            txns.append(
                {
                    "transaction_id": f"PDF_{seq:04d}",
                    "document_id": document_id,
                    "date": m.group("date"),
                    "description": m.group("desc").strip(),
                    "reference": m.group("ref").strip(),
                    "debit": _norm_line_amount(m.group("debit")),
                    "credit": _norm_line_amount(m.group("credit")),
                    "running_balance": _norm_line_amount(m.group("balance")),
                    "currency": currency,
                    "source_page": rec.get("page", 1),
                    "source_bbox": rec.get("bbox"),
                    "raw_extracted_text": text,
                    "extraction_method": extraction_method,
                    "extraction_confidence": rec.get("confidence", 1.0),
                }
            )
            seq += 1
        return txns
