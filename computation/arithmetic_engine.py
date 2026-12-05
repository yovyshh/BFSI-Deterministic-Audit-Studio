"""
Deterministic Arithmetic Engine.
Uses Python Decimal exclusively — zero float operations.
"""

from __future__ import annotations

from decimal import Decimal
from typing import Iterable, Optional

from config import ROUNDING_POLICY, ZERO_DECIMAL
from schemas.money import get_quantize_unit


class ArithmeticEngine:
    """Pure Decimal arithmetic primitives for BFSI financial computations."""

    @staticmethod
    def add(values: Iterable[Decimal]) -> Decimal:
        total = ZERO_DECIMAL
        for v in values:
            if not isinstance(v, Decimal):
                raise TypeError(f"ArithmeticEngine.add requires Decimal, got {type(v).__name__}")
            total += v
        return total

    @staticmethod
    def subtract(a: Decimal, b: Decimal) -> Decimal:
        if not isinstance(a, Decimal) or not isinstance(b, Decimal):
            raise TypeError("ArithmeticEngine.subtract requires Decimal operands.")
        return a - b

    @staticmethod
    def average(values: list[Decimal], currency: Optional[str] = None) -> Optional[Decimal]:
        if not values:
            return None
        total = ArithmeticEngine.add(values)
        raw_avg = total / Decimal(len(values))
        return raw_avg.quantize(get_quantize_unit(currency), rounding=ROUNDING_POLICY)

    @staticmethod
    def percentage(part: Decimal, whole: Decimal) -> Optional[Decimal]:
        if not isinstance(part, Decimal) or not isinstance(whole, Decimal):
            raise TypeError("ArithmeticEngine.percentage requires Decimal operands.")
        if whole == ZERO_DECIMAL:
            return None
        return ((part / whole) * Decimal("100")).quantize(Decimal("0.01"), rounding=ROUNDING_POLICY)
