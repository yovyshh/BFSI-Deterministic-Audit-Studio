"""Precomputed financial summary and transaction analytics schemas."""

from __future__ import annotations

from decimal import Decimal
from typing import Any, Dict, Optional
from pydantic import BaseModel, ConfigDict, Field, field_serializer

from .money import format_money


class FinancialSummary(BaseModel):
    """Precomputed financial summary stored per document version and audit run."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    document_id: str
    document_version: int
    audit_run_id: str
    currency: str
    opening_balance: Optional[Decimal] = None
    reported_closing_balance: Optional[Decimal] = None
    calculated_closing_balance: Optional[Decimal] = None
    closing_balance_variance: Optional[Decimal] = None
    total_credits: Decimal
    total_debits: Decimal
    net_movement: Decimal
    calculated_net_movement: Optional[Decimal] = None
    reported_net_movement_implied: Optional[Decimal] = None
    net_movement_distortion: Optional[Decimal] = None
    non_contra_income: Optional[Decimal] = None
    non_contra_expenditure: Optional[Decimal] = None
    gross_volume: Decimal
    transaction_count: int
    credit_transaction_count: int
    debit_transaction_count: int
    zero_value_transaction_count: int = 0
    missing_amount_transaction_count: int = 0

    @field_serializer(
        "opening_balance",
        "reported_closing_balance",
        "calculated_closing_balance",
        "closing_balance_variance",
        "total_credits",
        "total_debits",
        "net_movement",
        "calculated_net_movement",
        "reported_net_movement_implied",
        "net_movement_distortion",
        "non_contra_income",
        "non_contra_expenditure",
        "gross_volume",
    )
    def _serialize_money(self, value: Optional[Decimal]) -> Optional[str]:
        return format_money(value, currency=self.currency)


class TransactionAnalytics(BaseModel):
    """Precomputed deterministic transaction analytics."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    document_id: str
    document_version: int
    audit_run_id: str
    currency: str
    highest_credit: Optional[Dict[str, Any]] = None
    highest_debit: Optional[Dict[str, Any]] = None
    lowest_credit: Optional[Dict[str, Any]] = None
    lowest_debit: Optional[Dict[str, Any]] = None
    average_transaction_value: Optional[Decimal] = None
    average_credit_value: Optional[Decimal] = None
    average_debit_value: Optional[Decimal] = None
    daily_totals: Dict[str, Dict[str, str]] = Field(default_factory=dict)
    monthly_totals: Dict[str, Dict[str, str]] = Field(default_factory=dict)
    grouped_by_channel: Dict[str, Dict[str, Any]] = Field(default_factory=dict)

    @field_serializer(
        "average_transaction_value",
        "average_credit_value",
        "average_debit_value",
    )
    def _serialize_avg(self, value: Optional[Decimal]) -> Optional[str]:
        return format_money(value, currency=self.currency)
