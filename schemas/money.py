"""
Strict Decimal money parsing, quantization, and JSON string formatting.

Financial Safety Policy:
  - Binary floating-point (Python float) is strictly rejected for all monetary
    values to eliminate IEEE-754 representation errors.
  - Currency precision is driven by config.CURRENCY_PRECISION with ROUND_HALF_UP.
  - JSON payloads always represent monetary values as canonical decimal strings.
"""

from __future__ import annotations

from decimal import Decimal, InvalidOperation
from typing import Any, Optional

from config import CURRENCY_PRECISION, DEFAULT_CURRENCY_DECIMALS, ROUNDING_POLICY


def get_quantize_unit(currency: Optional[str] = None) -> Decimal:
    decimals = CURRENCY_PRECISION.get((currency or "").upper(), DEFAULT_CURRENCY_DECIMALS)
    if decimals <= 0:
        return Decimal("1")
    return Decimal("1." + "0" * decimals)


def parse_decimal_strict(value: Any, field_name: str = "amount") -> Optional[Decimal]:
    """
    Strictly parse a monetary value into Python Decimal.
    Rejects float and bool. Accepts None, Decimal, int, or clean decimal strings.
    """
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"Field '{field_name}' cannot be boolean: {value!r}")
    if isinstance(value, float):
        raise ValueError(
            f"Field '{field_name}' received float ({value!r}); "
            "monetary values must use Decimal or decimal strings, never float."
        )
    if isinstance(value, Decimal):
        if not value.is_finite():
            raise ValueError(f"Field '{field_name}' must be a finite Decimal.")
        return value
    if isinstance(value, int):
        return Decimal(value)
    if isinstance(value, str):
        cleaned = value.strip().replace(",", "")
        if cleaned == "":
            return None
        try:
            dec = Decimal(cleaned)
        except InvalidOperation as exc:
            raise ValueError(
                f"Field '{field_name}' has invalid decimal representation: {value!r}"
            ) from exc
        if not dec.is_finite():
            raise ValueError(f"Field '{field_name}' must be a finite Decimal.")
        return dec
    raise ValueError(
        f"Field '{field_name}' has unsupported monetary type {type(value).__name__}: {value!r}"
    )


def quantize_money(value: Decimal, currency: Optional[str] = None) -> Decimal:
    if not isinstance(value, Decimal):
        raise TypeError(f"quantize_money expects Decimal, got {type(value).__name__}")
    return value.quantize(get_quantize_unit(currency), rounding=ROUNDING_POLICY)


def format_money(value: Optional[Decimal], currency: Optional[str] = None) -> Optional[str]:
    if value is None:
        return None
    q = quantize_money(value, currency=currency)
    decimals = CURRENCY_PRECISION.get((currency or "").upper(), DEFAULT_CURRENCY_DECIMALS)
    return f"{q:.{decimals}f}"
