"""
Local Ministral-3 8B AuditV4 llama-server Client & Vision OCR Adapter.

Connects the BFSI Deterministic Audit Engine to a running `llama-server.exe`
instance serving:
  - Model: Ministral-3-8B-Reasoning-2512-AuditV4.Q8_0.gguf
  - Vision mmproj: Ministral-3-8B-Reasoning-2512.BF16-mmproj.gguf
  - Chat template: chat_template.jinja
  - Default BFSI system prompt: system_prompt_bfsi.txt
"""

from __future__ import annotations

import base64
from datetime import datetime
import json
import mimetypes
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

import requests

from config import PROJECT_ROOT
from extraction.ocr_interface import BaseOCRAdapter, OCRPageResult
from schemas.normalizer import normalize_numeric_string

DEFAULT_LLAMA_SERVER_URL: str = os.environ.get("BFSI_LLAMA_SERVER_URL", "http://127.0.0.1:8081").rstrip("/")
DEFAULT_LLAMA_SERVER_BIN: str = os.environ.get(
    "BFSI_LLAMA_SERVER_BIN",
    r"C:\Users\Windows 11 Pro\llama.cpp\llama-server.exe",
)

_GGUF_DIR: Path = Path(
    os.environ.get("BFSI_GGUF_DIR", str(PROJECT_ROOT.parent / "ministral3_14b_reasoning_gguf"))
)
DEFAULT_MODEL_PATH: Path = Path(
    os.environ.get("BFSI_MODEL_PATH", str(_GGUF_DIR / "Ministral-3-14B-Reasoning-2512-Q4_K_M.gguf"))
)
DEFAULT_MMPROJ_PATH: Path = Path(
    os.environ.get("BFSI_MMPROJ_PATH", str(_GGUF_DIR / "Ministral-3-14B-Reasoning-2512-BF16-mmproj.gguf"))
)
DEFAULT_CHAT_TEMPLATE_PATH: Path = Path(
    os.environ.get("BFSI_CHAT_TEMPLATE_PATH", str(_GGUF_DIR / "chat_template.jinja"))
)
DEFAULT_SYSTEM_PROMPT_PATH: Path = Path(
    os.environ.get("BFSI_SYSTEM_PROMPT_PATH", str(_GGUF_DIR / "system_prompt_bfsi.txt"))
)

_THINK_BLOCK_RE = re.compile(r"\[THINK\](.*?)\[/THINK\]", flags=re.DOTALL | re.IGNORECASE)
_XML_THINK_RE = re.compile(r"<think>(.*?)</think>", flags=re.DOTALL | re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", flags=re.IGNORECASE | re.MULTILINE)
_DASH_PLACEHOLDERS = {"", "-", "—", "–", "--", "n/a", "na", "none", "null", "nil"}
_DATE_FORMATS = ("%Y-%m-%d", "%d-%b-%Y", "%d-%B-%Y", "%d/%m/%Y", "%d-%m-%Y", "%b %d, %Y", "%B %d, %Y")


def _clean_money_str(val: Any, default_zero: bool = False) -> Optional[str]:
    """
    Normalize visible monetary strings:
      - Converts OCR space-separated decimals ('90,000 00' -> '90000.00')
      - Normalizes Indian/US ('8,54,20,000.00') and European ('5.270.934,81') grouping
      - Maps dash/blank/NIL placeholders to '0.00' (when default_zero=True) or None
    """
    if val is None:
        return "0.00" if default_zero else None
    text = str(val).strip()
    if text.lower() in _DASH_PLACEHOLDERS:
        return "0.00" if default_zero else None
    is_neg = text.startswith("(") and text.endswith(")")
    if is_neg:
        text = text[1:-1].strip()
    cleaned, _ = normalize_numeric_string(text)
    if not cleaned or cleaned.lower() in _DASH_PLACEHOLDERS:
        return "0.00" if default_zero else None
    if not re.match(r"^[+-]?\d+(?:\.\d+)?$", cleaned):
        return "0.00" if default_zero else None
    if is_neg and not cleaned.startswith("-"):
        cleaned = f"-{cleaned}"
    return cleaned


def _normalize_date_str(val: Any) -> str:
    """Convert common bank statement date formats to strict YYYY-MM-DD when unambiguous."""
    text = str(val or "").strip()
    if not text:
        return ""
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(text, fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue
    return text


def _parse_structured_vision_json(
    raw_text: str,
    doc_id: str,
    source_filename: str,
    engine_name: str,
) -> Optional[Dict[str, Any]]:
    """Parse structured JSON emitted by VisionOCRAdapter into a canonical FinancialDocument dict."""
    if not raw_text or not raw_text.strip():
        return None

    cleaned = _CODE_FENCE_RE.sub("", raw_text).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None

    try:
        payload = json.loads(cleaned[start : end + 1])
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, dict):
        return None

    currency = str(payload.get("currency") or "INR").strip().upper() or "INR"
    method = f"image:{engine_name}"

    # Support side-by-side T-account Income & Expenditure statements
    income_items = payload.get("income_items")
    expenditure_items = payload.get("expenditure_items")
    if isinstance(income_items, list) or isinstance(expenditure_items, list):
        default_date = _normalize_date_str(payload.get("default_date")) or "2023-03-31"
        if not re.match(r"^\d{4}-\d{2}-\d{2}$", default_date):
            default_date = "2023-03-31"

        t_txns: List[Dict[str, Any]] = []

        def _ingest_side(items: List[Any], side: str, prefix: str) -> None:
            for idx, it in enumerate(items or [], start=1):
                if not isinstance(it, dict):
                    continue
                desc = str(it.get("description") or it.get("details") or "").strip()
                if not desc or desc.lower().startswith("total"):
                    continue
                raw_amt = it.get("amount")
                is_blank = raw_amt is None or str(raw_amt).strip() == ""
                cleaned_amt = None if is_blank else _clean_money_str(raw_amt, default_zero=False)
                sl_no = it.get("sl_no") or idx
                t_txns.append(
                    {
                        "transaction_id": f"{prefix}_{idx:04d}",
                        "document_id": doc_id,
                        "date": default_date,
                        "description": desc,
                        "reference": f"{prefix}-{sl_no}",
                        "debit": "0.00" if side == "income" else cleaned_amt,
                        "credit": cleaned_amt if side == "income" else "0.00",
                        "running_balance": None,
                        "currency": currency,
                        "source_page": 1,
                        "source_bbox": None,
                        "raw_extracted_text": f"[{side.upper()} #{sl_no}] {desc} | raw_amount={raw_amt!r}",
                        "extraction_method": method,
                        "extraction_confidence": 0.92,
                        "raw_fields": {
                            "side": side,
                            "sl_no": sl_no,
                            "raw_amount_text": "" if raw_amt is None else str(raw_amt),
                            "is_blank_null": is_blank,
                        },
                    }
                )

        _ingest_side(income_items or [], "income", "INC")
        _ingest_side(expenditure_items or [], "expenditure", "EXP")

        return {
            "document_id": doc_id,
            "statement_id": str(payload.get("statement_id") or doc_id),
            "document_type": "income_expenditure_statement",
            "account_reference": str(payload.get("account_reference") or payload.get("institution_name") or "").strip(),
            "currency": currency,
            "statement_period": payload.get("statement_period"),
            "opening_balance": None,
            "reported_closing_balance": None,
            "reported_total_credits": _clean_money_str(
                payload.get("reported_total_credits") or payload.get("printed_income_total"), default_zero=False
            ),
            "reported_total_debits": _clean_money_str(
                payload.get("reported_total_debits") or payload.get("printed_expenditure_total"), default_zero=False
            ),
            "reported_transaction_count": None,
            "extraction_method": method,
            "source_filename": source_filename,
            "transactions": t_txns,
        }

    if payload.get("document_type") == "audit_schedule" or isinstance(payload.get("schedule_items"), list):
        schedule_items = payload.get("schedule_items") or []
        s_txns: List[Dict[str, Any]] = []
        default_date = _normalize_date_str(payload.get("default_date")) or "2024-12-31"
        for idx, item in enumerate(schedule_items, start=1):
            if not isinstance(item, dict):
                continue
            desc = str(item.get("description") or "").strip()
            if not desc:
                continue
            sl_val = str(item.get("sl_no") or idx).strip()
            sec_val = str(item.get("section") or "SCHEDULE").strip().upper()
            raw_amt = item.get("amount")
            clean_amt = _clean_money_str(raw_amt, default_zero=False)
            is_blank = clean_amt is None
            s_txns.append({
                "transaction_id": f"SCH_{idx:04d}",
                "row_uid": f"SCH_{idx:04d}",
                "document_id": doc_id,
                "sl_no": sl_val,
                "section": sec_val,
                "date": default_date,
                "description": desc,
                "reference": f"SCH-{sl_val}",
                "debit": clean_amt if clean_amt is not None else "0.00",
                "credit": "0.00",
                "amount": clean_amt,
                "is_blank_amount": is_blank,
                "running_balance": None,
                "currency": currency,
                "source_page": 1,
                "source_bbox": None,
                "raw_extracted_text": f"[{sec_val} #{sl_val}] {desc} | amount={raw_amt!r}",
                "extraction_method": method,
                "extraction_confidence": 0.92,
                "raw_fields": {
                    "side": sec_val,
                    "sl_no": sl_val,
                    "raw_amount_text": str(raw_amt) if raw_amt is not None else None,
                    "is_blank_null": is_blank,
                },
            })
        return {
            "document_id": doc_id,
            "statement_id": str(payload.get("statement_id") or doc_id),
            "document_type": "invoice_or_ledger",
            "account_reference": str(payload.get("account_reference") or payload.get("institution_name") or "").strip(),
            "currency": currency,
            "statement_period": payload.get("statement_period"),
            "opening_balance": None,
            "reported_closing_balance": None,
            "reported_total_credits": _clean_money_str(payload.get("reported_total_credits"), default_zero=False),
            "reported_total_debits": _clean_money_str(
                payload.get("reported_total_debits") or payload.get("printed_total"), default_zero=False
            ),
            "reported_transaction_count": None,
            "extraction_method": method,
            "source_filename": source_filename,
            "transactions": s_txns,
        }

    raw_txns = payload.get("transactions")
    if not isinstance(raw_txns, list):
        return None

    txns: List[Dict[str, Any]] = []
    seq = 1
    for item in raw_txns:
        if not isinstance(item, dict):
            continue
        desc = str(item.get("description") or "").strip()
        debit = _clean_money_str(item.get("debit"), default_zero=True) or "0.00"
        credit = _clean_money_str(item.get("credit"), default_zero=True) or "0.00"

        # Exclude header/footer summary rows accidentally included by the vision model
        desc_lower = desc.lower()
        if (desc_lower.startswith("opening balance") or desc_lower.startswith("transaction totals")) and debit == "0.00" and credit == "0.00":
            continue
        if desc_lower.startswith("transaction totals"):
            continue

        ref_raw = item.get("reference")
        ref_str = str(ref_raw).strip() if ref_raw is not None else ""
        ref = None if ref_str.lower() in _DASH_PLACEHOLDERS else ref_str

        txn_id = str(item.get("transaction_id") or "").strip() or f"IMG_{seq:04d}"
        date_str = _normalize_date_str(item.get("date"))
        bal = _clean_money_str(item.get("running_balance"), default_zero=False)
        conf_val = item.get("extraction_confidence", 0.92)
        try:
            conf = float(conf_val)
        except (TypeError, ValueError):
            conf = 0.92

        txns.append(
            {
                "transaction_id": txn_id,
                "document_id": doc_id,
                "date": date_str,
                "description": desc,
                "reference": ref,
                "debit": debit,
                "credit": credit,
                "running_balance": bal,
                "currency": str(item.get("currency") or currency).strip().upper() or currency,
                "source_page": int(item.get("source_page") or 1),
                "source_bbox": item.get("source_bbox"),
                "raw_extracted_text": item.get("raw_extracted_text")
                or f"{date_str} | {ref or '-'} | {desc} | {debit} | {credit} | {bal or ''}",
                "extraction_method": method,
                "extraction_confidence": conf,
            }
        )
        seq += 1

    rep_count = payload.get("reported_transaction_count")
    try:
        reported_txn_count = int(rep_count) if rep_count is not None else None
    except (TypeError, ValueError):
        reported_txn_count = None

    return {
        "document_id": doc_id,
        "statement_id": str(payload.get("statement_id") or doc_id),
        "document_type": str(payload.get("document_type") or "bank_statement"),
        "account_reference": str(payload.get("account_reference") or "").strip(),
        "currency": currency,
        "statement_period": payload.get("statement_period"),
        "opening_balance": _clean_money_str(payload.get("opening_balance"), default_zero=False),
        "reported_closing_balance": _clean_money_str(payload.get("reported_closing_balance"), default_zero=False),
        "reported_total_credits": _clean_money_str(payload.get("reported_total_credits"), default_zero=False),
        "reported_total_debits": _clean_money_str(payload.get("reported_total_debits"), default_zero=False),
        "reported_transaction_count": reported_txn_count,
        "extraction_method": method,
        "source_filename": source_filename,
        "transactions": txns,
    }


def load_default_system_prompt() -> str:
    """Load system_prompt_bfsi.txt if present, otherwise return a safe default."""
    if DEFAULT_SYSTEM_PROMPT_PATH.exists():
        return DEFAULT_SYSTEM_PROMPT_PATH.read_text(encoding="utf-8").strip()
    return (
        "You are an enterprise-grade multimodal BFSI and Financial Audit AI Assistant. "
        "Base every claim strictly on verified context or attached documents. Never invent numbers."
    )


def split_think_tags(text: str) -> Tuple[str, Optional[str]]:
    """
    Separate Ministral [THINK]...[/THINK] (or <think>...</think>) reasoning traces
    from the final user-facing answer. Handles unclosed opening tags gracefully.
    """
    if not text:
        return "", None

    thoughts: List[str] = []
    cleaned = text

    for pattern in (_THINK_BLOCK_RE, _XML_THINK_RE):
        matches = pattern.findall(cleaned)
        if matches:
            thoughts.extend(m.strip() for m in matches if m and m.strip())
            cleaned = pattern.sub("", cleaned)

    # Handle unclosed [THINK] or <think> if max_tokens cut off mid-thought
    for open_tag in ("[THINK]", "<think>"):
        idx = cleaned.lower().find(open_tag.lower())
        if idx != -1:
            trailing = cleaned[idx + len(open_tag) :].strip()
            if trailing:
                thoughts.append(trailing)
            cleaned = cleaned[:idx]

    reasoning = "\n\n".join(thoughts).strip() if thoughts else None
    return cleaned.strip(), reasoning


def encode_image_to_data_url(image_path: Path) -> str:
    """Read an image file and encode it as a base64 data URL."""
    mime, _ = mimetypes.guess_type(str(image_path))
    if not mime or not mime.startswith("image/"):
        mime = "image/png"
    b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def preprocess_image_to_data_url(image_path: Path) -> str:
    """
    Enhance low-resolution or noisy financial statement images before vision OCR:
      - Applies OpenCV deskewing + LAB CLAHE glare normalization + upscaling
      - Converts to RGB PNG base64 data URL
    Falls back to Pillow or raw base64 encoding if OpenCV/Pillow fail.
    """
    from extraction.image_preprocessor import preprocess_image_cv2

    prep_path, is_tmp = preprocess_image_cv2(image_path)
    try:
        if is_tmp:
            b64 = base64.b64encode(prep_path.read_bytes()).decode("ascii")
            return f"data:image/png;base64,{b64}"
    finally:
        if is_tmp and prep_path.exists():
            try:
                prep_path.unlink()
            except OSError:
                pass

    try:
        from io import BytesIO
        from PIL import Image, ImageEnhance, ImageOps

        with Image.open(image_path) as raw_img:
            img = ImageOps.exif_transpose(raw_img).convert("RGB")
            w, h = img.size
            if min(w, h) < 1400:
                scale = min(1400.0 / max(1, min(w, h)), 2400.0 / max(1, max(w, h)))
                if scale > 1.05:
                    img = img.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)
            img = ImageEnhance.Contrast(img).enhance(1.15)
            img = ImageEnhance.Sharpness(img).enhance(1.20)
            buf = BytesIO()
            img.save(buf, format="PNG")
            b64 = base64.b64encode(buf.getvalue()).decode("ascii")
            return f"data:image/png;base64,{b64}"
    except Exception:  # noqa: BLE001
        return encode_image_to_data_url(image_path)


@dataclass
class LlamaChatResult:
    content: str
    reasoning: Optional[str] = None
    usage: Dict[str, Any] = field(default_factory=dict)
    latency_ms: int = 0
    model: str = "Ministral-3-14B-Reasoning-2512-Q4_K_M"
    finish_reason: Optional[str] = None


class LlamaServerClient:
    """HTTP client for a local OpenAI-compatible llama.cpp `llama-server`."""

    def __init__(self, base_url: str = DEFAULT_LLAMA_SERVER_URL) -> None:
        self.base_url = base_url.rstrip("/")

    def health(self, timeout: float = 3.0) -> Dict[str, Any]:
        """Check whether llama-server is online, loading, or offline."""
        try:
            resp = requests.get(f"{self.base_url}/health", timeout=timeout)
            payload: Any
            try:
                payload = resp.json()
            except ValueError:
                payload = {"raw": resp.text}

            if resp.status_code == 200:
                return {"status": "online", "http_status": 200, "detail": payload}
            if resp.status_code == 503:
                return {"status": "loading", "http_status": 503, "detail": payload}
            return {"status": "offline", "http_status": resp.status_code, "detail": payload}
        except requests.RequestException as exc:
            return {"status": "offline", "http_status": None, "detail": str(exc)}

    def chat(
        self,
        messages: List[Dict[str, Any]],
        temperature: float = 0.2,
        max_tokens: int = 1536,
        timeout: float = 180.0,
        response_format: Optional[Dict[str, Any]] = None,
    ) -> LlamaChatResult:
        """Send a chat completion request to llama-server and split reasoning traces."""
        t0 = time.perf_counter()
        payload: Dict[str, Any] = {
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if response_format is not None:
            payload["response_format"] = response_format
        resp = requests.post(
            f"{self.base_url}/v1/chat/completions",
            json=payload,
            timeout=timeout,
        )
        resp.raise_for_status()
        data = resp.json()
        latency_ms = int((time.perf_counter() - t0) * 1000)

        choices = data.get("choices") or []
        finish_reason = choices[0].get("finish_reason") if choices else None
        msg = choices[0].get("message", {}) if choices else {}
        raw_content = msg.get("content") or ""
        raw_reasoning = msg.get("reasoning_content")

        clean_content, tag_reasoning = split_think_tags(raw_content)
        reasoning_parts = [
            part.strip()
            for part in (raw_reasoning, tag_reasoning)
            if isinstance(part, str) and part.strip()
        ]
        merged_reasoning = "\n\n".join(reasoning_parts) if reasoning_parts else None
        if not clean_content and merged_reasoning:
            # If the model spent all tokens in reasoning without closing, expose reasoning notice
            clean_content = raw_content.strip()

        return LlamaChatResult(
            content=clean_content,
            reasoning=merged_reasoning,
            usage=data.get("usage") or {},
            latency_ms=latency_ms,
            model=data.get("model") or "Ministral-3-14B-Reasoning-2512-Q4_K_M",
            finish_reason=finish_reason,
        )

    def chat_stream(
        self,
        messages: List[Dict[str, Any]],
        temperature: float = 0.2,
        max_tokens: int = 2048,
        timeout: float = 180.0,
        response_format: Optional[Dict[str, Any]] = None,
    ) -> Iterator[Dict[str, Any]]:
        """Stream real tokens from llama-server /v1/chat/completions (SSE)."""
        payload: Dict[str, Any] = {
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
        }
        if response_format is not None:
            payload["response_format"] = response_format

        in_think = False
        tag_buf = ""
        finish_reason: Optional[str] = None

        def _emit_text(text: str) -> Iterator[Dict[str, Any]]:
            nonlocal in_think, tag_buf
            buf = tag_buf + text
            tag_buf = ""
            while buf:
                if not in_think:
                    idx = buf.find("[THINK]")
                    if idx != -1:
                        if idx > 0:
                            yield {"type": "content", "delta": buf[:idx]}
                        buf = buf[idx + 7 :]
                        in_think = True
                        continue
                    # Hold partial "[THINK]" prefix if split across chunks
                    partial = next(
                        (k for k in range(min(len(buf), 6), 0, -1) if "[THINK]".startswith(buf[-k:])),
                        0,
                    )
                    if partial:
                        if len(buf) > partial:
                            yield {"type": "content", "delta": buf[:-partial]}
                        tag_buf = buf[-partial:]
                    else:
                        yield {"type": "content", "delta": buf}
                    break
                else:
                    idx = buf.find("[/THINK]")
                    if idx != -1:
                        if idx > 0:
                            yield {"type": "reasoning", "delta": buf[:idx]}
                        buf = buf[idx + 8 :]
                        in_think = False
                        continue
                    partial = next(
                        (k for k in range(min(len(buf), 7), 0, -1) if "[/THINK]".startswith(buf[-k:])),
                        0,
                    )
                    if partial:
                        if len(buf) > partial:
                            yield {"type": "reasoning", "delta": buf[:-partial]}
                        tag_buf = buf[-partial:]
                    else:
                        yield {"type": "reasoning", "delta": buf}
                    break

        with (
            __import__("httpx").Client(timeout=timeout) as client
        ):
            with client.stream("POST", f"{self.base_url}/v1/chat/completions", json=payload) as resp:
                resp.raise_for_status()
                for raw_line in resp.iter_lines():
                    if not raw_line:
                        continue
                    line = raw_line.strip()
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue
                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    c0 = choices[0]
                    if c0.get("finish_reason"):
                        finish_reason = c0["finish_reason"]
                    delta = c0.get("delta") or {}
                    rc = delta.get("reasoning_content")
                    if rc:
                        yield {"type": "reasoning", "delta": rc}
                    ct = delta.get("content")
                    if ct:
                        yield from _emit_text(ct)

        if tag_buf:
            yield {"type": "reasoning" if in_think else "content", "delta": tag_buf}
        yield {"type": "done", "finish_reason": finish_reason}

    def chat_with_image(
        self,
        system_prompt: str,
        user_text: str,
        image_data_url: Optional[str] = None,
        history: Optional[List[Dict[str, Any]]] = None,
        temperature: float = 0.2,
        max_tokens: int = 1536,
        timeout: float = 180.0,
    ) -> LlamaChatResult:
        """Send a text or multimodal (image + text) conversation turn."""
        messages: List[Dict[str, Any]] = []
        if system_prompt and system_prompt.strip():
            messages.append({"role": "system", "content": system_prompt.strip()})

        if history:
            for item in history:
                role = item.get("role")
                content = item.get("content")
                if role in {"user", "assistant"} and content:
                    messages.append({"role": role, "content": content})

        if image_data_url:
            user_content: Any = [
                {"type": "image_url", "image_url": {"url": image_data_url}},
                {"type": "text", "text": user_text},
            ]
        else:
            user_content = user_text

        messages.append({"role": "user", "content": user_content})
        return self.chat(messages=messages, temperature=temperature, max_tokens=max_tokens, timeout=timeout)

    def make_auditv4_callable(
        self,
        temperature: float = 0.1,
        max_tokens: int = 1024,
        timeout: float = 180.0,
    ) -> Tuple[Callable[[str, str], str], Dict[str, Any]]:
        """
        Build a `model_callable(system_prompt, user_prompt) -> str` for `AuditV4Adapter`
        alongside a mutable telemetry dictionary capturing reasoning, usage, and latency.
        """
        telemetry: Dict[str, Any] = {}

        def _call(system_prompt: str, user_prompt: str) -> str:
            res = self.chat(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=temperature,
                max_tokens=max_tokens,
                timeout=timeout,
            )
            telemetry["reasoning"] = res.reasoning
            telemetry["usage"] = res.usage
            telemetry["latency_ms"] = res.latency_ms
            telemetry["model"] = res.model
            return res.content

        return _call, telemetry

    _INTENT_SYSTEM_PROMPT = (
        "You are the intent-defining router for a deterministic BFSI Financial Audit Engine. "
        "Classify the user's question into ONE controlled QueryPlan JSON object. "
        "Output ONLY valid JSON with no markdown fences or commentary."
    )

    def classify_intent(
        self,
        user_question: str,
        document_id: Optional[str] = None,
        comparison_document_id: Optional[str] = None,
        timeout: float = 45.0,
    ) -> Optional[Any]:
        """Use Ministral-3-14B-Reasoning-2512 to classify user intent into a validated QueryPlan."""
        import uuid as _uuid
        from schemas.query import QueryCategory, QueryPlan

        prompt = (
            f"USER_QUESTION: {user_question}\n"
            f"DOCUMENT_ID: {document_id}\n"
            f"COMPARISON_DOCUMENT_ID: {comparison_document_id}\n\n"
            "Return JSON with these keys:\n"
            "- category: one of SUMMARY_RETRIEVAL, TRANSACTION_RETRIEVAL, FILTERED_TRANSACTION_QUERY, "
            "AUDIT_RESULT_RETRIEVAL, ON_DEMAND_CALCULATION, DOCUMENT_COMPARISON, ADDITIONAL_AUDIT, "
            "CLARIFICATION_REQUIRED, UNSUPPORTED_QUERY\n"
            "  IMPORTANT: 'Does this statement reconcile?' or 'balanced?' (with no second document) is ALWAYS "
            "AUDIT_RESULT_RETRIEVAL with rule_id='BAL-002' (NEVER DOCUMENT_COMPARISON unless COMPARISON_DOCUMENT_ID is given or two documents are named).\n"
            "- metric_key (only for SUMMARY_RETRIEVAL): one of total_credits, total_debits, opening_balance, "
            "closing_balance, net_movement, highest_credit, highest_debit, average_transaction_value, "
            "transaction_count, full_summary (or null)\n"
            "- rule_id (only for AUDIT_RESULT_RETRIEVAL): BAL-001, BAL-002 (reconciliation), BAL-003 (running balance), "
            "DUP-001 (duplicates), MIS-001 (missing), QUAL-001 (quality), or null for all findings\n"
            "- filters (dict): optional keys direction ('debit'|'credit'), min_amount, max_amount, start_date, end_date, "
            "keyword, reference, transaction_id\n"
            "- calculation_spec (dict): for ON_DEMAND_CALCULATION use "
            "{'operation': 'exclude_transaction_closing_balance', 'exclude_transaction_ids': ['T002']} or "
            "{'operation': 'date_range_sum', 'start_date': 'YYYY-MM-DD', 'end_date': 'YYYY-MM-DD', 'direction': null|'debit'|'credit'}; "
            "for ADDITIONAL_AUDIT use {'profile_name': 'BANK_STATEMENT_INTEGRITY'|'BANK_RECONCILIATION'|'INVOICE_VERIFICATION'|'TRANSACTION_VALIDATION'}\n"
            "- comparison_document_id: string or null\n"
            "- clarification_prompt: string or null\n"
            "- unsupported_reason: string or null"
        )
        try:
            res = self.chat(
                messages=[
                    {"role": "system", "content": self._INTENT_SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.0,
                max_tokens=512,
                timeout=timeout,
            )
            cleaned = _CODE_FENCE_RE.sub("", res.content).strip()
            start, end = cleaned.find("{"), cleaned.rfind("}")
            if start == -1 or end <= start:
                return None
            raw = json.loads(cleaned[start : end + 1])
            cat = QueryCategory(raw["category"])
            return QueryPlan(
                query_id=f"QRY-{_uuid.uuid4().hex[:8]}",
                user_question=user_question,
                category=cat,
                document_id=document_id,
                comparison_document_id=raw.get("comparison_document_id") or comparison_document_id,
                metric_key=raw.get("metric_key"),
                rule_id=raw.get("rule_id"),
                filters=raw.get("filters") or {},
                calculation_spec=raw.get("calculation_spec") or {},
                clarification_prompt=raw.get("clarification_prompt"),
                unsupported_reason=raw.get("unsupported_reason"),
            )
        except Exception:  # noqa: BLE001
            return None

    def make_intent_callable(self) -> Callable[[str, Optional[str], Optional[str]], Optional[Any]]:
        """Return a callable(question, document_id, comparison_document_id) -> Optional[QueryPlan]."""
        def _intent(q: str, doc_id: Optional[str], cmp_id: Optional[str]) -> Optional[Any]:
            return self.classify_intent(q, document_id=doc_id, comparison_document_id=cmp_id)

        return _intent


class VisionOCRAdapter(BaseOCRAdapter):
    """
    Multimodal OCR adapter backed by local Ministral-3 8B AuditV4 (`mmproj` vision).

    Transcribes financial statement images or scanned PDF pages line-by-line so
    the deterministic parser (`PDFExtractor._build_payload_from_lines`) can extract
    structured fields and transactions without guessing or fabricating values.
    """

    engine_name = "ministral3_auditv4_vision"

    _OCR_SYSTEM_PROMPT = (
        "You are a precision financial OCR transcription engine. "
        "Transcribe ALL visible text from the attached financial document image line-by-line. "
        "Format each transaction row as: YYYY-MM-DD | REFERENCE | DESCRIPTION | DEBIT | CREDIT | RUNNING_BALANCE "
        "using 0.00 for any blank or dash debit/credit cell, and strip commas/currency symbols from amounts. "
        "Include header lines such as Account Number, Currency, Opening Balance, Total Credits, "
        "Total Debits, and Closing Balance if visible. Output plain text lines only, no markdown tables."
    )

    _STRUCTURED_JSON_SYSTEM_PROMPT = (
        "You are a precision financial statement extraction engine. "
        "Read ONLY what is visibly printed in the attached bank statement image. "
        "NEVER invent numbers, NEVER recalculate or force-balance totals, and NEVER omit duplicate rows. "
        "Return ONLY valid JSON matching the requested schema with no markdown fences or commentary."
    )

    _STRUCTURED_JSON_USER_PROMPT = (
        "Extract the financial statement into a SINGLE JSON object. Choose the layout that matches the document:\n\n"
        "CASE A — Standard Bank Statement (chronological rows with Debit/Credit/Balance):\n"
        "{\n"
        '  "document_type": "bank_statement",\n'
        '  "account_reference": "string",\n'
        '  "currency": "INR/USD/...",\n'
        '  "statement_period": "string or null",\n'
        '  "opening_balance": "plain decimal string or null",\n'
        '  "reported_closing_balance": "plain decimal string or null",\n'
        '  "reported_total_debits": "plain decimal string if printed, else null",\n'
        '  "reported_total_credits": "plain decimal string if printed, else null",\n'
        '  "reported_transaction_count": null,\n'
        '  "transactions": [\n'
        '    {"date": "YYYY-MM-DD", "description": "...", "reference": "or null", "debit": "0.00", "credit": "0.00", "running_balance": "or null"}\n'
        "  ]\n"
        "}\n\n"
        "CASE B — Side-by-Side T-Account / Income & Expenditure Statement (Income on left, Expenditure on right):\n"
        "{\n"
        '  "document_type": "income_expenditure_statement",\n'
        '  "institution_name": "string",\n'
        '  "currency": "INR",\n'
        '  "statement_period": "e.g. 2022-23",\n'
        '  "default_date": "fiscal year end YYYY-MM-DD (e.g. 2023-03-31 for 2022-23)",\n'
        '  "printed_income_total": "plain decimal string from Income Total row",\n'
        '  "printed_expenditure_total": "plain decimal string from Expenditure Total row",\n'
        '  "income_items": [\n'
        '    {"sl_no": 1, "description": "exact text", "amount": "verbatim text or null if cell is blank"}\n'
        "  ],\n"
        '  "expenditure_items": [\n'
        '    {"sl_no": 1, "description": "exact text", "amount": "verbatim text or null if cell is blank"}\n'
        "  ]\n"
        "}\n\n"
        "CASE C — Any Other Financial/Audit Schedule, KYC/UBO Ownership Chain, LCR/RWA, or SoD Table:\n"
        "{\n"
        '  "document_type": "audit_schedule",\n'
        '  "account_reference": "entity/institution name",\n'
        '  "currency": "USD/EUR/INR",\n'
        '  "statement_period": "string or null",\n'
        '  "reported_total_debits": "printed grand/control total if present, else null",\n'
        '  "schedule_items": [\n'
        '    {"sl_no": "1 or row ID (e.g. SH-03, IN-2011)", "section": "TABLE_SECTION_NAME", "description": "MUST include EVERY non-amount column separated by | (e.g. Role/Entity | User/Owner | Date | Status: Compliant or Non-Compliant/Exception)", "amount": "primary numeric value or percentage (plain decimal) or null if blank"}\n'
        "  ]\n"
        "}\n\n"
        "Critical Rules:\n"
        "1. NEVER invent numbers or recalculate totals — copy printed totals verbatim.\n"
        "2. In CASE C, NEVER drop Status/Compliance/Exception/Flag columns — always include them in `description` (e.g. `... | Status: Non-Compliant`). For multi-period tables (`Current Period` vs `Prior Period`), extract the Current Period figure into `amount`.\n"
        "3. For blank/empty/`NIL`/`-` amount cells, output `null` (do NOT convert blank cells to 0.00); for printed `00.00` or `0.00`, keep `\"0.00\"`.\n"
        "4. Convert European numbers (`5.270.934,81`) into standard dot-decimals (`5270934.81`), or preserve them verbatim.\n"
        "5. Do NOT confuse treasury/account codes inside descriptions (e.g. `130/131`, `290/297`, `210-212`) with amounts.\n"
        "6. If an amount has a space instead of a decimal dot (e.g. `90,000 00`), preserve it or write `90000.00` (NEVER `9000000.00`).\n"
        "7. Output ONLY valid JSON."
    )

    def __init__(self, client: Optional[LlamaServerClient] = None) -> None:
        self.client = client or LlamaServerClient()

    def extract_structured_document(
        self,
        file_path: Path,
        document_id: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Use AuditV4 multimodal vision to extract a canonical statement payload directly from an image."""
        path = Path(file_path)
        if self.client.health().get("status") != "online":
            return None

        doc_id = document_id or path.stem.upper()
        try:
            data_url = preprocess_image_to_data_url(path)
            res = self.client.chat_with_image(
                system_prompt=self._STRUCTURED_JSON_SYSTEM_PROMPT,
                user_text=self._STRUCTURED_JSON_USER_PROMPT,
                image_data_url=data_url,
                temperature=0.0,
                max_tokens=3072,
                timeout=180.0,
            )
            return _parse_structured_vision_json(
                raw_text=res.content,
                doc_id=doc_id,
                source_filename=path.name,
                engine_name=self.engine_name,
            )
        except Exception:  # noqa: BLE001
            return None

    def _transcribe_data_url(self, page_number: int, data_url: str) -> OCRPageResult:
        try:
            res = self.client.chat_with_image(
                system_prompt=self._OCR_SYSTEM_PROMPT,
                user_text=(
                    "Transcribe every header line and transaction row visible in this financial document "
                    "accurately, one row per line. Never invent or calculate missing numbers."
                ),
                image_data_url=data_url,
                temperature=0.0,
                max_tokens=2048,
                timeout=180.0,
            )
            raw_text = res.content.strip()
            lines = [
                {"page": page_number, "text": ln.strip(), "bbox": None, "confidence": 0.90}
                for ln in raw_text.splitlines()
                if ln.strip()
            ]
            return OCRPageResult(
                page_number=page_number,
                raw_text=raw_text,
                lines=lines,
                mean_confidence=0.90 if lines else 0.0,
                engine_name=self.engine_name,
            )
        except Exception:  # noqa: BLE001
            return OCRPageResult(
                page_number=page_number,
                raw_text="",
                lines=[],
                mean_confidence=0.0,
                engine_name=f"{self.engine_name}_error",
            )

    def extract_pages(self, file_path: Path) -> List[OCRPageResult]:
        path = Path(file_path)
        if self.client.health().get("status") != "online":
            return [
                OCRPageResult(
                    page_number=1,
                    raw_text="",
                    lines=[],
                    mean_confidence=0.0,
                    engine_name=f"{self.engine_name}_offline",
                )
            ]

        if path.suffix.lower() == ".pdf":
            try:
                import pymupdf
            except ImportError:
                return [OCRPageResult(page_number=1, raw_text="", lines=[], mean_confidence=0.0, engine_name=self.engine_name)]

            results: List[OCRPageResult] = []
            with pymupdf.open(str(path)) as pdf:
                for idx, page in enumerate(pdf, start=1):
                    pix = page.get_pixmap(dpi=150)
                    b64 = base64.b64encode(pix.tobytes("png")).decode("ascii")
                    results.append(self._transcribe_data_url(idx, f"data:image/png;base64,{b64}"))
            return results or [OCRPageResult(page_number=1, raw_text="", lines=[], mean_confidence=0.0, engine_name=self.engine_name)]

        data_url = preprocess_image_to_data_url(path)
        return [self._transcribe_data_url(1, data_url)]
