"""Clean terminal formatters for CLI outputs."""

from __future__ import annotations

from typing import Any, Dict, List

from schemas.query import GroundedAnswer


class ResponseFormatter:
    """Formats audit runs, summaries, comparisons, and grounded answers for CLI display."""

    BAR = "=" * 76

    @classmethod
    def format_summary(cls, summary: Dict[str, Any], metrics: Dict[str, Any]) -> str:
        curr = summary.get("currency", "")
        lines = [
            cls.BAR,
            f"PRECOMPUTED FINANCIAL SUMMARY | Document: {summary.get('document_id')} (v{summary.get('document_version')})",
            f"Audit Run ID             : {summary.get('audit_run_id')}",
            cls.BAR,
            f"Opening Balance          : {curr} {summary.get('opening_balance')}",
            f"Total Credits (Deposits) : {curr} {summary.get('total_credits')} ({summary.get('credit_transaction_count')} txns)",
            f"Total Debits (Withdraws) : {curr} {summary.get('total_debits')} ({summary.get('debit_transaction_count')} txns)",
            f"Net Movement             : {curr} {summary.get('net_movement')}",
            f"Calculated Closing Bal   : {curr} {summary.get('calculated_closing_balance')}",
            f"Reported Closing Bal     : {curr} {summary.get('reported_closing_balance')}",
            f"Closing Variance         : {curr} {summary.get('closing_balance_variance')}",
            f"Transaction Count        : {summary.get('transaction_count')}",
            f"Average Txn Value        : {curr} {metrics.get('average_transaction_value')}",
            cls.BAR,
        ]
        return "\n".join(lines)

    @classmethod
    def format_audit(cls, run: Dict[str, Any], findings: List[Dict[str, Any]]) -> str:
        lines = [
            cls.BAR,
            f"DETERMINISTIC AUDIT REPORT | Document: {run.get('document_id')} (v{run.get('document_version')})",
            f"Audit Run ID        : {run.get('audit_run_id')} | Profile: {run.get('profile_name')}",
            f"Extraction Status   : {run.get('extraction_status')}",
            f"Data Quality Status : {run.get('data_quality_status')}",
            f"OVERALL AUDIT STATUS: {run.get('overall_audit_status')}",
            cls.BAR,
            "Rule Findings:",
        ]
        for f in findings:
            lines.append(
                f"  [{f['status']:7s}] {f['rule_id']} v{f['rule_version']} | {f['rule_name']} ({f['reason_code']})"
            )
            lines.append(f"            {f['summary']}")
        lines.append(cls.BAR)
        return "\n".join(lines)

    @classmethod
    def format_answer(cls, ans: GroundedAnswer) -> str:
        lines = [
            cls.BAR,
            f"GROUNDED ANSWER [{ans.answer_status} | Result={ans.result_status.value}]",
            f"Category   : {ans.query_category.value if ans.query_category else 'N/A'}"
            + (" (HYPOTHETICAL)" if ans.is_hypothetical else ""),
            cls.BAR,
            ans.answer,
            "-" * 76,
            f"Source Documents    : {', '.join(ans.source_documents) or 'None'}",
            f"Evidence References : {', '.join(ans.evidence_references[:8]) or 'None'}",
        ]
        if ans.limitations:
            lines.append(f"Limitations         : {'; '.join(ans.limitations)}")
        lines.append(cls.BAR)
        return "\n".join(lines)
