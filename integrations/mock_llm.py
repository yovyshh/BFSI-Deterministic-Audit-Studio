"""
Runtime-Agnostic LLM Adapter Interface & Deterministic MockLLMAdapter.

MockLLMAdapter allows full end-to-end testing of evidence-grounded Q&A without
requiring a running Ministral 3 AuditV4 server. It NEVER calculates or invents
numbers — it formats verified figures directly from the retrieved context.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict

from schemas.document import AuditStatus
from schemas.query import GroundedAnswer, QueryCategory


class BaseLLMAdapter(ABC):
    """Abstract interface that Ministral 3 AuditV4 (or MockLLM) implements."""

    @abstractmethod
    def generate_grounded_answer(self, context_bundle: Dict[str, Any]) -> GroundedAnswer:
        """Produce a GroundedAnswer strictly from verified retrieved context."""
        raise NotImplementedError


class MockLLMAdapter(BaseLLMAdapter):
    """Deterministic, zero-hallucination mock LLM for offline testing & CI."""

    def generate_grounded_answer(self, context_bundle: Dict[str, Any]) -> GroundedAnswer:
        cat = QueryCategory(context_bundle["query_category"])
        ans_status = context_bundle["answer_status"]
        res_status = AuditStatus(context_bundle["result_status"])
        docs = list(context_bundle.get("source_documents") or [])
        ev_refs = list(context_bundle.get("evidence_references") or [])
        lims = list(context_bundle.get("limitations") or [])
        is_hyp = bool(context_bundle.get("is_hypothetical", False))
        data = context_bundle.get("verified_data") or {}

        if ans_status == "CLARIFICATION_REQUIRED":
            answer = data.get("clarification_prompt") or "Clarification required to answer this question."
        elif ans_status == "UNSUPPORTED":
            answer = data.get("unsupported_reason") or "This query is not supported by the deterministic audit engine."
        elif ans_status == "UNAVAILABLE":
            answer = f"Information unavailable: {data.get('unavailable_reason', 'Requested data not found.')}"
        elif cat == QueryCategory.SUMMARY_RETRIEVAL:
            answer = self._format_summary_answer(data, res_status)
        elif cat == QueryCategory.AUDIT_RESULT_RETRIEVAL or cat == QueryCategory.ADDITIONAL_AUDIT:
            answer = self._format_audit_answer(data, res_status)
        elif cat in {QueryCategory.TRANSACTION_RETRIEVAL, QueryCategory.FILTERED_TRANSACTION_QUERY}:
            answer = self._format_transaction_answer(data)
        elif cat == QueryCategory.ON_DEMAND_CALCULATION:
            answer = self._format_calc_answer(data)
        elif cat == QueryCategory.DOCUMENT_COMPARISON:
            answer = self._format_comparison_answer(data)
        else:
            answer = "Retrieved verified context, but no formatter was matched."

        if lims and ans_status == "ANSWERED":
            answer += f" Note: {' '.join(lims)}"

        return GroundedAnswer(
            answer=answer,
            answer_status=ans_status,
            result_status=res_status,
            source_documents=docs,
            evidence_references=ev_refs,
            limitations=lims,
            is_hypothetical=is_hyp,
            query_category=cat,
            grounded_data=data,
        )

    @staticmethod
    def _format_summary_answer(data: Dict[str, Any], status: AuditStatus) -> str:
        s = data.get("summary") or {}
        m = data.get("metrics") or {}
        curr = s.get("currency", "")
        key = data.get("metric_key")

        if key == "total_credits":
            return f"Total deposits (credits) for {s.get('document_id')}: {curr} {s.get('total_credits')} across {s.get('credit_transaction_count')} credit transaction(s)."
        if key == "total_debits":
            return f"Total withdrawals (debits) for {s.get('document_id')}: {curr} {s.get('total_debits')} across {s.get('debit_transaction_count')} debit transaction(s)."
        if key == "opening_balance":
            return f"Opening balance for {s.get('document_id')}: {curr} {s.get('opening_balance')}."
        if key == "closing_balance":
            return (
                f"Reported closing balance: {curr} {s.get('reported_closing_balance')}; "
                f"Calculated closing balance: {curr} {s.get('calculated_closing_balance')} "
                f"(variance: {curr} {s.get('closing_balance_variance')})."
            )
        if key == "net_movement":
            return f"Net movement (Credits - Debits) for {s.get('document_id')}: {curr} {s.get('net_movement')}."
        if key == "highest_credit":
            hc = m.get("highest_credit")
            return f"Highest credit: {curr} {hc['amount']} ({hc['transaction_id']} on {hc['date']})." if hc else "No credit transactions found."
        if key == "highest_debit":
            hd = m.get("highest_debit")
            return f"Highest debit: {curr} {hd['amount']} ({hd['transaction_id']} on {hd['date']})." if hd else "No debit transactions found."
        if key == "average_transaction_value":
            return f"Average transaction value: {curr} {m.get('average_transaction_value')}."
        if key == "transaction_count":
            return (
                f"Total transactions: {s.get('transaction_count')} "
                f"({s.get('credit_transaction_count')} credits, {s.get('debit_transaction_count')} debits)."
            )
        return (
            f"Summary for {s.get('document_id')} [{status.value}]: Opening={curr} {s.get('opening_balance')}, "
            f"Credits={curr} {s.get('total_credits')}, Debits={curr} {s.get('total_debits')}, "
            f"Calculated Closing={curr} {s.get('calculated_closing_balance')}, "
            f"Reported Closing={curr} {s.get('reported_closing_balance')}."
        )

    @staticmethod
    def _format_audit_answer(data: Dict[str, Any], status: AuditStatus) -> str:
        findings = data.get("findings") or []
        req_rule = data.get("requested_rule_id")
        if req_rule and findings:
            f = findings[0]
            return f"[{f['rule_id']} — {f['status']}] {f['summary']}"
        run = data.get("audit_run") or {}
        counts = run.get("status_counts") or {}
        failures = run.get("confirmed_failures") or []
        fail_str = "; ".join(f"{x['rule_id']}: {x['reason_code']}" for x in failures) if failures else "None"
        return (
            f"Audit status for {run.get('document_id')} (v{run.get('document_version')}): {status.value}. "
            f"Counts={counts}. Confirmed failures: {fail_str}."
        )

    @staticmethod
    def _format_transaction_answer(data: Dict[str, Any]) -> str:
        count = data.get("count", 0)
        txns = data.get("transactions") or []
        if count == 0:
            return f"No transactions matched filters {data.get('filters')}."
        preview = "; ".join(
            f"{t['transaction_id']} ({t['date']}, Dr={t['debit']}, Cr={t['credit']}, Ref={t['reference']})"
            for t in txns[:5]
        )
        more = f" (+{count - 5} more)" if count > 5 else ""
        return f"Found {count} matching transaction(s): {preview}{more}."

    @staticmethod
    def _format_calc_answer(data: Dict[str, Any]) -> str:
        calc = data.get("calculation") or {}
        out = calc.get("output_values") or {}
        curr = out.get("currency", "")
        if calc.get("operation") == "exclude_transaction_closing_balance":
            return (
                f"Hypothetical closing balance excluding {calc.get('input_values', {}).get('excluded_transaction_ids')}: "
                f"{curr} {out.get('hypothetical_closing_balance')} "
                f"(official reported closing balance remains {curr} {out.get('official_reported_closing_balance')})."
            )
        return (
            f"On-demand calculation ({calc.get('operation')}): "
            f"Credits={curr} {out.get('total_credits')}, Debits={curr} {out.get('total_debits')}, "
            f"Net={curr} {out.get('net_movement')} across {out.get('matched_transaction_count')} transaction(s)."
        )

    @staticmethod
    def _format_comparison_answer(data: Dict[str, Any]) -> str:
        c = data.get("comparison") or {}
        return (
            f"Comparison ({c.get('left_document_id')} vs {c.get('right_document_id')}): "
            f"{c.get('matched_count')} matched, {c.get('conflicting_count')} conflicting, "
            f"{c.get('unmatched_left_count')} unmatched in left, {c.get('unmatched_right_count')} unmatched in right, "
            f"{c.get('ambiguous_count')} ambiguous."
        )
