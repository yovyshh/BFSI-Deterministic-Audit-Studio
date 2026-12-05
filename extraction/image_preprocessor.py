"""
Phase 4: OpenCV Geometric & Illumination Normalization + Math-Guided BBox Re-OCR.

Provides:
  - `preprocess_image_cv2`: EXIF transpose, deskewing, LAB CLAHE glare/shadow flattening,
    and resolution upscaling for camera/scan financial document images.
  - `crop_bbox_to_data_url`: High-resolution row crop from normalized bbox coordinates.
  - `math_guided_reocr`: When BAL-003 (running balance) or INV-001 (Qty * Rate != Amount)
    flags a row that carries `source_bbox`, re-crops that row at higher DPI and runs a
    targeted second-opinion Vision read—accepting the patch ONLY if the math invariant flips
    from FAIL to PASS.
"""

from __future__ import annotations

import base64
import logging
import tempfile
from decimal import Decimal
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from schemas.normalizer import normalize_amount

logger = logging.getLogger("bfsi_engine.image_preprocessor")


def preprocess_image_cv2(image_path: Path, min_width: int = 1600) -> Tuple[Path, bool]:
    """
    Apply OpenCV deskewing, CLAHE contrast/glare normalization, and upscaling.
    Returns `(temp_or_original_path, is_temp_file)`. Falls back safely to `(image_path, False)`.
    """
    path = Path(image_path)
    if path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}:
        return path, False
    try:
        import cv2
        import numpy as np
        from PIL import Image, ImageOps

        with Image.open(path) as pil_img:
            pil_rgb = ImageOps.exif_transpose(pil_img).convert("RGB")
            img = cv2.cvtColor(np.array(pil_rgb), cv2.COLOR_RGB2BGR)

        h, w = img.shape[:2]
        if w < min_width:
            scale = min(float(min_width) / max(1, w), 2.5)
            if scale > 1.05:
                img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC)
                h, w = img.shape[:2]

        # Estimate small text/table skew angle via Otsu thresholded foreground pixels
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        inv = cv2.bitwise_not(gray)
        _, thresh = cv2.threshold(inv, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        coords = np.column_stack(np.where(thresh > 0))
        if len(coords) > 200:
            rect = cv2.minAreaRect(coords)
            angle = rect[-1]
            if angle < -45:
                angle = -(90 + angle)
            else:
                angle = -angle
            # Only deskew plausible small tilt angles (0.4 deg to 12 deg)
            if 0.4 <= abs(angle) <= 12.0:
                center = (w // 2, h // 2)
                mat = cv2.getRotationMatrix2D(center, angle, 1.0)
                img = cv2.warpAffine(
                    img, mat, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
                )

        # Flatten uneven phone-photo illumination/glare via LAB CLAHE on L channel
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l_eq = clahe.apply(l_ch)
        merged = cv2.merge((l_eq, a_ch, b_ch))
        norm_bgr = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)

        tmp_fd = tempfile.NamedTemporaryFile(prefix="bfsi_prep_", suffix=".png", delete=False)
        tmp_path = Path(tmp_fd.name)
        tmp_fd.close()
        cv2.imwrite(str(tmp_path), norm_bgr)
        return tmp_path, True
    except Exception as exc:  # noqa: BLE001
        logger.debug("OpenCV preprocessing skipped for %s: %s", path.name, exc)
        return path, False


def crop_bbox_to_data_url(
    image_path: Path,
    bbox: List[float],
    padding_px: int = 16,
    upscale: float = 2.0,
) -> Optional[str]:
    """Crop `[x0, y0, x1, y1]` (pixel or 0..1 normalized coords) and return PNG data URL."""
    if not bbox or len(bbox) != 4:
        return None
    try:
        from io import BytesIO
        from PIL import Image, ImageOps

        with Image.open(image_path) as raw_img:
            img = ImageOps.exif_transpose(raw_img).convert("RGB")
            w, h = img.size
            x0, y0, x1, y1 = [float(v) for v in bbox]
            if max(abs(x0), abs(y0), abs(x1), abs(y1)) <= 1.5:
                x0, x1 = x0 * w, x1 * w
                y0, y1 = y0 * h, y1 * h
            left = max(0, int(min(x0, x1)) - padding_px)
            top = max(0, int(min(y0, y1)) - padding_px)
            right = min(w, int(max(x0, x1)) + padding_px)
            bottom = min(h, int(max(y0, y1)) + padding_px)
            if right - left < 10 or bottom - top < 10:
                return None
            crop = img.crop((left, top, right, bottom))
            if upscale > 1.0:
                crop = crop.resize(
                    (int(crop.width * upscale), int(crop.height * upscale)),
                    Image.Resampling.LANCZOS,
                )
            buf = BytesIO()
            crop.save(buf, format="PNG")
            return f"data:image/png;base64,{base64.b64encode(buf.getvalue()).decode('ascii')}"
    except Exception:  # noqa: BLE001
        return None


def math_guided_reocr_invoice_rows(
    image_path: Path,
    raw_payload: Dict[str, Any],
    llama_client: Any,
    max_repairs: int = 5,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """
    Self-healing loop for invoice/schedule rows carrying `source_bbox`:
    when `quantity * unit_rate != amount`, crop the failing row at 2x resolution,
    re-read via Vision LLM, and accept the patch ONLY if `qty * rate == amount` holds.
    """
    if llama_client is None or llama_client.health().get("status") != "online":
        return raw_payload, []
    txns = raw_payload.get("transactions")
    if not isinstance(txns, list) or not txns:
        return raw_payload, []

    repairs: List[Dict[str, Any]] = []
    attempts = 0
    for txn in txns:
        if attempts >= max_repairs:
            break
        bbox = txn.get("source_bbox")
        if not bbox or txn.get("quantity") is None or txn.get("unit_rate") is None:
            continue
        q_val = normalize_amount(txn.get("quantity")).value
        r_val = normalize_amount(txn.get("unit_rate")).value
        a_val = normalize_amount(txn.get("amount")).value
        if q_val is None or r_val is None or a_val is None:
            continue
        if abs((q_val * r_val) - a_val) <= Decimal("0.01"):
            continue

        data_url = crop_bbox_to_data_url(image_path, bbox)
        if not data_url:
            continue
        attempts += 1
        try:
            res = llama_client.chat_with_image(
                system_prompt="Read ONLY the printed numbers in this cropped table row. Return JSON: {\"quantity\":\"...\",\"unit_rate\":\"...\",\"amount\":\"...\"}.",
                user_text="Extract quantity, unit_rate, and amount verbatim.",
                image_data_url=data_url,
                temperature=0.0,
                max_tokens=256,
                timeout=60.0,
            )
            txt = res.content
            s_i, e_i = txt.find("{"), txt.rfind("}")
            if s_i == -1 or e_i <= s_i:
                continue
            import json
            patch = json.loads(txt[s_i : e_i + 1])
            nq = normalize_amount(patch.get("quantity")).value
            nr = normalize_amount(patch.get("unit_rate")).value
            na = normalize_amount(patch.get("amount")).value
            if nq is not None and nr is not None and na is not None and abs((nq * nr) - na) <= Decimal("0.01"):
                txn["quantity"] = str(nq)
                txn["unit_rate"] = str(nr)
                txn["amount"] = str(na)
                txn["debit"] = str(na)
                repairs.append({"transaction_id": txn.get("transaction_id"), "patched": {"quantity": str(nq), "unit_rate": str(nr), "amount": str(na)}})
        except Exception:  # noqa: BLE001
            continue

    return raw_payload, repairs
