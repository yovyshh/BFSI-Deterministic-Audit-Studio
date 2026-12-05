"""
Model-Independent Query Understanding & Intent Classifier.

Maps natural-language financial audit questions into one of 9 controlled
QueryCategory values with validated parameters (no arbitrary SQL or Python).
"""

from __future__ import annotations

import re
import uuid
from typing import Any, Callable, Dict, Optional

from schemas.query import QueryCategory, QueryPlan


class QueryUnderstanding:
    """Deterministic intent & parameter extractor for BFSI user questions."""

    UNSUPPORTED_PATTERNS = (
        r"\bpredict\b",
        r"\bforecast\b",
        r"\bstock\s+price\b",
        r"\binvestment\s+advice\b",
        r"\btax\s+advice\b",
        r"\bweather\b",
        r"\bselect\s+\*\s+from\b",
        r"\bdrop\s+table\b",
        r"\bexec\(",
        r"\beval\(",
        r"\bstandard\s+deviation\b",
        r"\bmonte\s+carlo\b",
    )

    @classmethod
    def parse(
        cls,
        user_question: str,
        document_id: Optional[str] = None,
        comparison_document_id: Optional[str] = None,
        intent_callable: Optional[Callable[[str, Optional[str], Optional[str]], Optional[QueryPlan]]] = None,
    ) -> QueryPlan:
        qid = f"QRY-{uuid.uuid4().hex[:8]}"
        q = (user_question or "").strip()
        ql = q.lower()

        if not q:
            return QueryPlan(
                query_id=qid,
                user_question=q,
                category=QueryCategory.CLARIFICATION_REQUIRED,
                document_id=document_id,
                clarification_prompt="Please provide a financial question to answer.",
            )

        # 1. Unsupported / unsafe queries (deterministic guardrail always runs first)
        for pat in cls.UNSUPPORTED_PATTERNS:
            if re.search(pat, ql):
                return QueryPlan(
                    query_id=qid,
                    user_question=q,
                    category=QueryCategory.UNSUPPORTED_QUERY,
                    document_id=document_id,
                    unsupported_reason=(
                        "This query requests an unsupported operation (forecasting, advisory, "
                        "statistical modeling, or unrestricted query execution)."
                    ),
                )

        # 2. Missing document_id check
        if not document_id:
            return QueryPlan(
                query_id=qid,
                user_question=q,
                category=QueryCategory.CLARIFICATION_REQUIRED,
                clarification_prompt="Please specify which document_id you would like to inspect.",
            )

        # 2b. Optional LLM intent-defining model (Ministral-3-14B-Reasoning-2512)
        if intent_callable is not None:
            llm_plan = intent_callable(q, document_id, comparison_document_id)
            if isinstance(llm_plan, QueryPlan):
                if llm_plan.category == QueryCategory.DOCUMENT_COMPARISON and not llm_plan.comparison_document_id:
                    # Never route single-doc reconciliation questions to DOCUMENT_COMPARISON with empty right_id
                    if any(k in ql for k in ("reconcil", "balanced", "mismatch", "variance")):
                        return QueryPlan(
                            query_id=qid,
                            user_question=q,
                            category=QueryCategory.AUDIT_RESULT_RETRIEVAL,
                            document_id=document_id,
                            rule_id="BAL-002",
                        )
                else:
                    return llm_plan

        # 3. Document comparison
        if any(k in ql for k in ("compare", "comparison", "versus", " vs ", "cash book", "cashbook")):
            if not comparison_document_id:
                # Try extracting a second document ID like STMT002 from the question
                found_ids = re.findall(r"\b([A-Z][A-Z0-9_]{2,})\b", q)
                other_ids = [fid for fid in found_ids if fid != document_id]
                if other_ids:
                    comparison_document_id = other_ids[0]
                else:
                    return QueryPlan(
                        query_id=qid,
                        user_question=q,
                        category=QueryCategory.CLARIFICATION_REQUIRED,
                        document_id=document_id,
                        clarification_prompt=(
                            "Please provide the second document_id (comparison_document_id) "
                            "to compare against this statement."
                        ),
                    )
            return QueryPlan(
                query_id=qid,
                user_question=q,
                category=QueryCategory.DOCUMENT_COMPARISON,
                document_id=document_id,
                comparison_document_id=comparison_document_id,
            )

        # 4. On-demand what-if exclusion / inclusion calculation
        excl_match = re.search(
            r"(?:exclude|excluding|without|remove|omit)\s+(?:transaction\s+)?([A-Za-z0-9_\-]+)",
            q,
            flags=re.IGNORECASE,
        ) or re.search(
            r"transaction\s+([A-Za-z0-9_\-]+)\s+(?:were|was|is|be)?\s*(?:excluded|removed|omitted)",
            q,
            flags=re.IGNORECASE,
        )
        if excl_match:
            txn_id = excl_match.group(1).strip().upper()
            return QueryPlan(
                query_id=qid,
                user_question=q,
                category=QueryCategory.ON_DEMAND_CALCULATION,
                document_id=document_id,
                calculation_spec={
                    "operation": "exclude_transaction_closing_balance",
                    "exclude_transaction_ids": [txn_id],
                },
            )

        # 5. Date-range sum calculation
        date_range = re.findall(r"(\d{4}-\d{2}-\d{2})", q)
        if len(date_range) >= 2 and any(k in ql for k in ("total", "sum", "how much", "amount")):
            direction = None
            if any(k in ql for k in ("withdraw", "debit", "spent", "outflow")):
                direction = "debit"
            elif any(k in ql for k in ("deposit", "credit", "inflow", "received")):
                direction = "credit"
            return QueryPlan(
                query_id=qid,
                user_question=q,
                category=QueryCategory.ON_DEMAND_CALCULATION,
                document_id=document_id,
                calculation_spec={
                    "operation": "date_range_sum",
                    "start_date": date_range[0],
                    "end_date": date_range[1],
                    "direction": direction,
                },
            )

        # 6. Additional audit profile trigger
        profile_match = re.search(
            r"\b(BANK_STATEMENT_INTEGRITY|BANK_RECONCILIATION|INVOICE_VERIFICATION|TRANSACTION_VALIDATION)\b",
            q,
            flags=re.IGNORECASE,
        )
        if profile_match and any(k in ql for k in ("run", "execute", "re-run", "rerun", "profile")):
            return QueryPlan(
                query_id=qid,
                user_question=q,
                category=QueryCategory.ADDITIONAL_AUDIT,
                document_id=document_id,
                calculation_spec={"profile_name": profile_match.group(1).upper()},
            )

        # 7. Filtered transaction query (above/below/over/under/between/channel)
        above_match = re.search(r"(?:above|over|greater\s+than|>|>=)\s*(?:₹|rs\.?|inr|\$|usd|eur|gbp)?\s*([\d,]+(?:\.\d{1,2})?)", ql)
        below_match = re.search(r"(?:below|under|less\s+than|<|<=)\s*(?:₹|rs\.?|inr|\$|usd|eur|gbp)?\s*([\d,]+(?:\.\d{1,2})?)", ql)
        if above_match or below_match or (len(date_range) >= 2 and any(k in ql for k in ("show", "list", "find", "transactions"))):
            filters: Dict[str, Any] = {}
            if any(k in ql for k in ("withdraw", "debit")):
                filters["direction"] = "debit"
            elif any(k in ql for k in ("deposit", "credit")):
                filters["direction"] = "credit"
            if above_match:
                filters["min_amount"] = above_match.group(1).replace(",", "")
            if below_match:
                filters["max_amount"] = below_match.group(1).replace(",", "")
            if len(date_range) >= 2:
                filters["start_date"] = date_range[0]
                filters["end_date"] = date_range[1]
            return QueryPlan(
                query_id=qid,
                user_question=q,
                category=QueryCategory.FILTERED_TRANSACTION_QUERY,
                document_id=document_id,
                filters=filters,
            )

        # 8. Audit result retrieval (reconciliation, duplicates, running balance, missing entries, audit status)
        if any(k in ql for k in ("reconcil", "balanced", "mismatch", "discrepanc", "variance")):
            return QueryPlan(
                query_id=qid,
                user_question=q,
                category=QueryCategory.AUDIT_RESULT_RETRIEVAL,
                document_id=document_id,
                rule_id="BAL-002",
            )
        if "running balance" in ql:
            return QueryPlan(
                query_id=qid,
                user_question=q,
                category=QueryCategory.AUDIT_RESULT_RETRIEVAL,
                document_id=document_id,
                rule_id="BAL-003",
            )
        if "duplicate" in ql:
            return QueryPlan(
                query_id=qid,
                user_question=q,
                category=QueryCategory.AUDIT_RESULT_RETRIEVAL,
                document_id=document_id,
                rule_id="DUP-001",
            )
        if "missing" in ql:
            return QueryPlan(
                query_id=qid,
                user_question=q,
                category=QueryCategory.AUDIT_RESULT_RETRIEVAL,
                document_id=document_id,
                rule_id="MIS-001",
            )
        if any(k in ql for k in ("audit", "finding", "issues", "quality", "status", "pass", "fail")):
            return QueryPlan(
                query_id=qid,
                user_question=q,
                category=QueryCategory.AUDIT_RESULT_RETRIEVAL,
                document_id=document_id,
                rule_id=None,
            )

        # 9. Summary retrieval (precomputed financial metrics)
        summary_map = [
            (("total deposit", "total credit", "amount deposited", "deposited", "credits"), "total_credits"),
            (("total withdrawal", "total debit", "amount withdrawn", "withdrawn", "debits"), "total_debits"),
            (("opening balance",), "opening_balance"),
            (("closing balance",), "closing_balance"),
            (("net movement", "net cash", "net flow"), "net_movement"),
            (("highest credit", "largest deposit", "max credit"), "highest_credit"),
            (("highest debit", "largest withdrawal", "max debit"), "highest_debit"),
            (("average", "mean"), "average_transaction_value"),
            (("how many", "transaction count", "number of transactions"), "transaction_count"),
            (("summary", "overview"), "full_summary"),
        ]
        for keywords, metric_key in summary_map:
            if any(k in ql for k in keywords):
                return QueryPlan(
                    query_id=qid,
                    user_question=q,
                    category=QueryCategory.SUMMARY_RETRIEVAL,
                    document_id=document_id,
                    metric_key=metric_key,
                )

        # 10. Transaction retrieval (all transactions or specific transaction ID)
        if any(k in ql for k in ("show all", "list transactions", "all transactions", "transaction ")):
            txn_match = re.search(r"\btransaction\s+([A-Za-z0-9_\-]+)", q, flags=re.IGNORECASE)
            filters = {"transaction_id": txn_match.group(1).upper()} if txn_match else {}
            return QueryPlan(
                query_id=qid,
                user_question=q,
                category=QueryCategory.TRANSACTION_RETRIEVAL,
                document_id=document_id,
                filters=filters,
            )

        # Fallback: ambiguous question -> ask for clarification
        return QueryPlan(
            query_id=qid,
            user_question=q,
            category=QueryCategory.CLARIFICATION_REQUIRED,
            document_id=document_id,
            clarification_prompt=(
                "Could you clarify your question? You can ask about totals (deposits/withdrawals), "
                "reconciliation/audit findings, filtered transactions, comparisons, or what-if exclusions."
            ),
        )
