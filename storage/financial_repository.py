"""
Financial Repository: stores and retrieves precomputed FinancialSummary and
TransactionAnalytics metrics tied to current audit runs.
"""

from __future__ import annotations

import json
from typing import Any, Dict, Optional

from schemas.financial_summary import FinancialSummary, TransactionAnalytics
from schemas.money import format_money
from .database import DatabaseManager


class FinancialRepository:
    """Persists and retrieves precomputed financial summaries and analytics."""

    def __init__(self, db: DatabaseManager) -> None:
        self.db = db

    def save_summary(self, summary: FinancialSummary) -> None:
        with self.db.connect() as conn:
            conn.execute(
                "UPDATE financial_summaries SET is_current = 0 WHERE document_id = ?",
                (summary.document_id,),
            )
            conn.execute(
                """
                INSERT INTO financial_summaries (
                    audit_run_id, document_id, document_version, currency,
                    opening_balance, reported_closing_balance, calculated_closing_balance,
                    closing_balance_variance, total_credits, total_debits, net_movement,
                    calculated_net_movement, reported_net_movement_implied,
                    net_movement_distortion, non_contra_income, non_contra_expenditure,
                    gross_volume, transaction_count, credit_transaction_count,
                    debit_transaction_count, zero_value_transaction_count,
                    missing_amount_transaction_count, is_current
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1)
                """,
                (
                    summary.audit_run_id,
                    summary.document_id,
                    summary.document_version,
                    summary.currency,
                    format_money(summary.opening_balance, summary.currency),
                    format_money(summary.reported_closing_balance, summary.currency),
                    format_money(summary.calculated_closing_balance, summary.currency),
                    format_money(summary.closing_balance_variance, summary.currency),
                    format_money(summary.total_credits, summary.currency),
                    format_money(summary.total_debits, summary.currency),
                    format_money(summary.net_movement, summary.currency),
                    format_money(summary.calculated_net_movement, summary.currency),
                    format_money(summary.reported_net_movement_implied, summary.currency),
                    format_money(summary.net_movement_distortion, summary.currency),
                    format_money(summary.non_contra_income, summary.currency),
                    format_money(summary.non_contra_expenditure, summary.currency),
                    format_money(summary.gross_volume, summary.currency),
                    summary.transaction_count,
                    summary.credit_transaction_count,
                    summary.debit_transaction_count,
                    summary.zero_value_transaction_count,
                    summary.missing_amount_transaction_count,
                ),
            )

    def save_analytics(self, analytics: TransactionAnalytics) -> None:
        payload = analytics.model_dump(mode="json")
        metric_items = [
            ("highest_credit", payload["highest_credit"]),
            ("highest_debit", payload["highest_debit"]),
            ("lowest_credit", payload["lowest_credit"]),
            ("lowest_debit", payload["lowest_debit"]),
            ("average_transaction_value", payload["average_transaction_value"]),
            ("average_credit_value", payload["average_credit_value"]),
            ("average_debit_value", payload["average_debit_value"]),
            ("daily_totals", payload["daily_totals"]),
            ("monthly_totals", payload["monthly_totals"]),
            ("grouped_by_channel", payload["grouped_by_channel"]),
        ]
        with self.db.connect() as conn:
            conn.execute(
                "UPDATE computed_metrics SET is_current = 0 WHERE document_id = ?",
                (analytics.document_id,),
            )
            for key, val in metric_items:
                conn.execute(
                    """
                    INSERT INTO computed_metrics (
                        audit_run_id, document_id, document_version,
                        metric_key, metric_value_json, is_current
                    ) VALUES (?, ?, ?, ?, ?, 1)
                    """,
                    (
                        analytics.audit_run_id,
                        analytics.document_id,
                        analytics.document_version,
                        key,
                        json.dumps(val),
                    ),
                )

    def get_current_summary(self, document_id: str) -> Optional[Dict[str, Any]]:
        with self.db.connect() as conn:
            row = conn.execute(
                """
                SELECT * FROM financial_summaries
                WHERE document_id = ? AND is_current = 1
                ORDER BY summary_id DESC LIMIT 1
                """,
                (document_id,),
            ).fetchone()
            return dict(row) if row is not None else None

    def get_current_metrics(self, document_id: str) -> Dict[str, Any]:
        with self.db.connect() as conn:
            rows = conn.execute(
                """
                SELECT metric_key, metric_value_json FROM computed_metrics
                WHERE document_id = ? AND is_current = 1
                """,
                (document_id,),
            ).fetchall()
        return {r["metric_key"]: json.loads(r["metric_value_json"]) for r in rows}
