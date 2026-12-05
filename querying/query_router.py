"""
Query Router: executes a validated QueryPlan against the Knowledge Store,
On-Demand Calculator, or Precomputation Pipeline, and returns a grounded context
package ready for AuditV4 / MockLLM.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

from audit.rule_executor import PrecomputationPipeline
from computation.transaction_matching import TransactionMatchingEngine
from schemas.document import AuditStatus, DataQualityStatus, ExtractionStatus
from schemas.query import QueryCategory, QueryPlan
from storage.audit_repository import AuditRepository
from storage.database import DatabaseManager
from storage.document_repository import DocumentRepository
from .context_builder import ContextBuilder
from .on_demand_calculator import OnDemandCalculator
from .query_understanding import QueryUnderstanding
from .result_retriever import ResultRetriever


class QueryRouter:
    """Routes controlled query categories to precomputed results or deterministic calculators."""

    def __init__(self, db: DatabaseManager) -> None:
        self.db = db
        self.doc_repo = DocumentRepository(db)
        self.audit_repo = AuditRepository(db)
        self.retriever = ResultRetriever(db)
        self.calculator = OnDemandCalculator(db)
        self.pipeline = PrecomputationPipeline(db)

    def route_and_retrieve(
        self,
        user_question: str,
        document_id: Optional[str] = None,
        comparison_document_id: Optional[str] = None,
        intent_callable: Optional[Callable[[str, Optional[str], Optional[str]], Optional[QueryPlan]]] = None,
    ) -> Dict[str, Any]:
        plan = QueryUnderstanding.parse(
            user_question=user_question,
            document_id=document_id,
            comparison_document_id=comparison_document_id,
            intent_callable=intent_callable,
        )

        # 1. Clarification or Unsupported
        if plan.category == QueryCategory.CLARIFICATION_REQUIRED:
            ctx = ContextBuilder.build(
                plan=plan,
                result_status=AuditStatus.NOT_RUN,
                source_documents=[document_id] if document_id else [],
                evidence_references=[],
                data={"clarification_prompt": plan.clarification_prompt},
                limitations=[plan.clarification_prompt or "Clarification required."],
                answer_status="CLARIFICATION_REQUIRED",
            )
            self._log(plan, ctx)
            return ctx

        if plan.category == QueryCategory.UNSUPPORTED_QUERY:
            ctx = ContextBuilder.build(
                plan=plan,
                result_status=AuditStatus.NOT_RUN,
                source_documents=[document_id] if document_id else [],
                evidence_references=[],
                data={"unsupported_reason": plan.unsupported_reason},
                limitations=[plan.unsupported_reason or "Unsupported query."],
                answer_status="UNSUPPORTED",
            )
            self._log(plan, ctx)
            return ctx

        doc_id = plan.document_id or ""

        # 2. Summary retrieval (from precomputed knowledge store)
        if plan.category == QueryCategory.SUMMARY_RETRIEVAL:
            bundle = self.retriever.get_summary_bundle(doc_id)
            if not bundle["available"]:
                return self._unavailable(plan, [doc_id], bundle["reason"])

            run = bundle["audit_run"]
            summary = bundle["summary"]
            metrics = bundle["metrics"]
            lims = self._quality_limitations(run)
            status = AuditStatus(run["overall_audit_status"])
            ev_refs = [run["audit_run_id"], f"SUMMARY:{doc_id}:v{run['document_version']}"]

            ctx = ContextBuilder.build(
                plan=plan,
                result_status=status,
                source_documents=[doc_id],
                evidence_references=ev_refs,
                data={
                    "metric_key": plan.metric_key,
                    "summary": summary,
                    "metrics": metrics,
                },
                limitations=lims,
            )
            self._log(plan, ctx)
            return ctx

        # 3. Audit result retrieval
        if plan.category == QueryCategory.AUDIT_RESULT_RETRIEVAL:
            bundle = self.retriever.get_audit_bundle(doc_id, rule_id=plan.rule_id)
            if not bundle["available"]:
                return self._unavailable(plan, [doc_id], bundle["reason"])

            run = bundle["audit_run"]
            findings = bundle["findings"]
            lims = self._quality_limitations(run)
            for f in findings:
                lims.extend(f.get("limitations") or [])

            if plan.rule_id and findings:
                status = AuditStatus(findings[0]["status"])
            else:
                status = AuditStatus(run["overall_audit_status"])

            ev_refs = [f["rule_id"] for f in findings] + [run["audit_run_id"]]
            ctx = ContextBuilder.build(
                plan=plan,
                result_status=status,
                source_documents=[doc_id],
                evidence_references=ev_refs,
                data={"audit_run": run, "findings": findings, "requested_rule_id": plan.rule_id},
                limitations=list(dict.fromkeys(lims)),
            )
            self._log(plan, ctx)
            return ctx

        # 4. Transaction retrieval & filtered transaction query
        if plan.category in {QueryCategory.TRANSACTION_RETRIEVAL, QueryCategory.FILTERED_TRANSACTION_QUERY}:
            bundle = self.retriever.get_filtered_transactions(doc_id, plan.filters)
            if not bundle["available"]:
                return self._unavailable(plan, [doc_id], bundle["reason"])

            run = bundle["audit_run"]
            txns = bundle["transactions"]
            lims = self._quality_limitations(run)
            ev_refs = [f"{doc_id}:{t['transaction_id']}" for t in txns]
            ctx = ContextBuilder.build(
                plan=plan,
                result_status=AuditStatus(run["overall_audit_status"]),
                source_documents=[doc_id],
                evidence_references=ev_refs,
                data={"filters": plan.filters, "count": bundle["count"], "transactions": txns},
                limitations=lims,
            )
            self._log(plan, ctx)
            return ctx

        # 5. On-demand deterministic calculation
        if plan.category == QueryCategory.ON_DEMAND_CALCULATION:
            check = self.retriever.ensure_current_processed(doc_id)
            if not check["available"]:
                return self._unavailable(plan, [doc_id], check["reason"])

            spec = plan.calculation_spec
            op = spec.get("operation")
            if op == "exclude_transaction_closing_balance":
                rec = self.calculator.exclude_transactions_closing_balance(
                    document_id=doc_id,
                    exclude_transaction_ids=spec["exclude_transaction_ids"],
                    user_question=plan.user_question,
                )
            elif op == "date_range_sum":
                rec = self.calculator.date_range_sum(
                    document_id=doc_id,
                    start_date=spec["start_date"],
                    end_date=spec["end_date"],
                    direction=spec.get("direction"),
                    user_question=plan.user_question,
                )
            else:
                return self._unavailable(plan, [doc_id], f"Unsupported calculation operation: {op}")

            run = check["audit_run"]
            lims = self._quality_limitations(run) + rec.limitations
            if rec.is_hypothetical:
                lims.append(
                    "This is a hypothetical what-if calculation and does not alter the official audit reconciliation."
                )

            status = AuditStatus.REVIEW if self._quality_limitations(run) or rec.limitations else AuditStatus.PASS
            ctx = ContextBuilder.build(
                plan=plan,
                result_status=status,
                source_documents=rec.document_ids,
                evidence_references=[rec.request_id] + rec.evidence_references,
                data={"calculation": rec.model_dump(mode="json")},
                limitations=list(dict.fromkeys(lims)),
                is_hypothetical=rec.is_hypothetical,
            )
            self._log(plan, ctx)
            return ctx

        # 6. Document comparison
        if plan.category == QueryCategory.DOCUMENT_COMPARISON:
            right_id = plan.comparison_document_id or ""
            left_doc = self.doc_repo.get_document(doc_id)
            right_doc = self.doc_repo.get_document(right_id)
            if left_doc is None or right_doc is None:
                missing = [d for d, obj in ((doc_id, left_doc), (right_id, right_doc)) if obj is None]
                return self._unavailable(plan, [doc_id, right_id], f"Missing document(s): {', '.join(missing)}.")

            cmp_res = TransactionMatchingEngine.compare_documents(left_doc, right_doc)
            if not cmp_res["currency_match"] or cmp_res["ambiguous_count"] > 0:
                status = AuditStatus.REVIEW
            elif cmp_res["conflicting_count"] > 0 or cmp_res["unmatched_left_count"] > 0 or cmp_res["unmatched_right_count"] > 0:
                status = AuditStatus.FAIL
            else:
                status = AuditStatus.PASS

            lims = []
            if not cmp_res["currency_match"]:
                lims.append(f"Currency mismatch ({left_doc.currency} vs {right_doc.currency}).")

            ctx = ContextBuilder.build(
                plan=plan,
                result_status=status,
                source_documents=[doc_id, right_id],
                evidence_references=["CMP-001", doc_id, right_id],
                data={"comparison": cmp_res},
                limitations=lims,
            )
            self._log(plan, ctx)
            return ctx

        # 7. Additional audit profile
        if plan.category == QueryCategory.ADDITIONAL_AUDIT:
            profile = plan.calculation_spec.get("profile_name", "BANK_STATEMENT_INTEGRITY")
            run_sum, _, _, findings = self.pipeline.process_document(doc_id, profile_name=profile)
            ctx = ContextBuilder.build(
                plan=plan,
                result_status=run_sum.overall_audit_status,
                source_documents=[doc_id],
                evidence_references=[run_sum.audit_run_id] + [f.rule_id for f in findings],
                data={
                    "audit_run": run_sum.model_dump(mode="json"),
                    "findings": [f.model_dump(mode="json") for f in findings],
                },
                limitations=[],
            )
            self._log(plan, ctx)
            return ctx

        return self._unavailable(plan, [doc_id], "Unable to route query.")

    def _unavailable(self, plan: QueryPlan, docs: List[str], reason: str) -> Dict[str, Any]:
        ctx = ContextBuilder.build(
            plan=plan,
            result_status=AuditStatus.NOT_RUN,
            source_documents=[d for d in docs if d],
            evidence_references=[],
            data={"unavailable_reason": reason},
            limitations=[reason],
            answer_status="UNAVAILABLE",
        )
        self._log(plan, ctx)
        return ctx

    @staticmethod
    def _quality_limitations(run: Dict[str, Any]) -> List[str]:
        lims: List[str] = []
        if run.get("extraction_status") != ExtractionStatus.ACCEPTABLE.value:
            lims.append(f"Extraction status is {run.get('extraction_status')}; verify source scan.")
        if run.get("data_quality_status") != DataQualityStatus.COMPLETE.value:
            lims.append(f"Data quality status is {run.get('data_quality_status')}; results retain uncertainty.")
        return lims

    def _log(self, plan: QueryPlan, ctx: Dict[str, Any]) -> None:
        self.audit_repo.log_query_or_calculation(
            request_id=plan.query_id,
            document_ids=ctx["source_documents"],
            query_category=plan.category.value,
            user_question=plan.user_question,
            is_hypothetical=ctx["is_hypothetical"],
            outputs={"result_status": ctx["result_status"], "answer_status": ctx["answer_status"]},
            evidence_refs=ctx["evidence_references"],
            answer_status=ctx["answer_status"],
        )
