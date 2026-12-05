"""
Unified End-to-End BFSI Deterministic Audit & Ministral-3 AuditV4 Pipeline.

Connects:
  Stage 1 (Ingest)   -> DocumentIngestionService (JSON / CSV / PDF / Vision OCR)
  Stage 2 (Validate & Compute & Audit) -> PrecomputationPipeline (Decimal math + SQLite store)
  Stage 3 (Query / Compare) -> QueryRouter + AuditV4Adapter (live llama-server or deterministic Mock)
  Stage 4 (Direct Model) -> Ministral-3 8B AuditV4 multimodal chat (text + image)
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from audit.rule_executor import PrecomputationPipeline
from config import DEFAULT_DB_PATH
from extraction.docling_adapter import DoclingOCRAdapter, is_docling_available
from extraction.ocr_interface import NoOpOCRAdapter
from ingestion.document_ingestion import DocumentIngestionService
from integrations.auditv4_adapter import AuditV4Adapter
from integrations.llama_server_client import (
    LlamaServerClient,
    VisionOCRAdapter,
    load_default_system_prompt,
)
from integrations.mock_llm import MockLLMAdapter
from querying.query_router import QueryRouter
from reporting.audit_report import AuditReportBuilder
from storage.audit_repository import AuditRepository
from storage.database import DatabaseManager
from storage.document_repository import DocumentRepository
from storage.financial_repository import FinancialRepository
from storage.transaction_repository import TransactionRepository


class BFSIAuditPipeline:
    """End-to-end orchestrator for deterministic BFSI auditing and AuditV4 inference."""

    def __init__(
        self,
        db: Optional[DatabaseManager] = None,
        llama_client: Optional[LlamaServerClient] = None,
    ) -> None:
        self.db = db or DatabaseManager(DEFAULT_DB_PATH)
        self.llama_client = llama_client or LlamaServerClient()
        self.doc_repo = DocumentRepository(self.db)
        self.fin_repo = FinancialRepository(self.db)
        self.audit_repo = AuditRepository(self.db)
        self.txn_repo = TransactionRepository(self.db)
        self.report_builder = AuditReportBuilder(self.db)
        self._docling_adapter: Optional[DoclingOCRAdapter] = None

    def _build_precomputation_payload(
        self,
        document_id: str,
        profile_name: str,
        run_summary: Any,
        summary: Any,
        analytics: Any,
        findings: List[Any],
        ingest_info: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        doc = self.doc_repo.get_document(document_id)
        run_dict = run_summary.model_dump(mode="json")
        sum_dict = summary.model_dump(mode="json")
        analytics_dict = analytics.model_dump(mode="json")
        findings_list = [f.model_dump(mode="json") for f in findings]

        steps = [
            {
                "step": "ingest",
                "label": "Document Ingest",
                "status": doc.extraction_status.value if doc else "DONE",
                "detail": (
                    f"{doc.extraction_method} | v{doc.version} | {len(doc.transactions)} txns"
                    if doc
                    else ""
                ),
            },
            {
                "step": "validate",
                "label": "3-Layer Validation",
                "status": run_dict.get("data_quality_status", "UNKNOWN"),
                "detail": f"Extraction={run_dict.get('extraction_status')} | Issues={len(run_dict.get('review_items', []))}",
            },
            {
                "step": "compute",
                "label": "Decimal Computation",
                "status": "COMPUTED",
                "detail": (
                    f"Credits={sum_dict.get('total_credits')} | Debits={sum_dict.get('total_debits')} "
                    f"| Variance={sum_dict.get('closing_balance_variance')}"
                ),
            },
            {
                "step": "audit",
                "label": f"Audit ({profile_name})",
                "status": run_dict.get("overall_audit_status", "UNKNOWN"),
                "detail": f"Counts={run_dict.get('status_counts')}",
            },
        ]

        return {
            "document_id": document_id,
            "profile_name": profile_name,
            "pipeline_steps": steps,
            "ingest": ingest_info,
            "document": doc.model_dump(mode="json") if doc else None,
            "run_summary": run_dict,
            "financial_summary": sum_dict,
            "analytics": analytics_dict,
            "findings": findings_list,
        }

    def ingest_and_process(
        self,
        file_path: Path,
        document_id: Optional[str] = None,
        profile_name: str = "BANK_STATEMENT_INTEGRITY",
        comparison_document_id: Optional[str] = None,
        use_vision_ocr: bool = True,
    ) -> Dict[str, Any]:
        """Run Stage 1 (Ingestion) and Stage 2 (Validation, Decimal Compute, Deterministic Audit)."""
        path = Path(file_path)
        if use_vision_ocr and is_docling_available():
            if self._docling_adapter is None:
                self._docling_adapter = DoclingOCRAdapter(llama_client=self.llama_client)
            ocr_adapter = self._docling_adapter
        elif use_vision_ocr and self.llama_client.health().get("status") == "online":
            ocr_adapter = VisionOCRAdapter(self.llama_client)
        else:
            ocr_adapter = NoOpOCRAdapter()
        ingestion_svc = DocumentIngestionService(self.db, ocr_adapter=ocr_adapter)
        doc = ingestion_svc.process_file(path, document_id=document_id)

        effective_profile = (
            "INCOME_EXPENDITURE_AUDIT"
            if (doc.document_type == "income_expenditure_statement" and profile_name == "BANK_STATEMENT_INTEGRITY")
            else profile_name
        )

        precomp = PrecomputationPipeline(self.db)
        run_sum, summary, analytics, findings = precomp.process_document(
            document_id=doc.document_id,
            profile_name=effective_profile,
            comparison_document_id=comparison_document_id,
        )

        ingest_info = {
            "document_id": doc.document_id,
            "version": doc.version,
            "transaction_count": len(doc.transactions),
            "extraction_method": doc.extraction_method,
            "extraction_status": doc.extraction_status.value,
            "data_quality_status": doc.data_quality_status.value,
            "ocr_engine": ocr_adapter.engine_name,
        }
        return self._build_precomputation_payload(
            document_id=doc.document_id,
            profile_name=profile_name,
            run_summary=run_sum,
            summary=summary,
            analytics=analytics,
            findings=findings,
            ingest_info=ingest_info,
        )

    def ingest_and_process_multi(
        self,
        file_paths: List[Path],
        document_id: Optional[str] = None,
        profile_name: str = "BANK_STATEMENT_INTEGRITY",
        comparison_document_id: Optional[str] = None,
        use_vision_ocr: bool = True,
    ) -> Dict[str, Any]:
        """Ingest multiple page files (e.g. p1 + p2 images) into a single combined FinancialDocument."""
        paths = [Path(p) for p in file_paths]
        if not paths:
            raise ValueError("No files provided for multi-page ingestion.")
        if len(paths) == 1:
            return self.ingest_and_process(
                file_path=paths[0],
                document_id=document_id,
                profile_name=profile_name,
                comparison_document_id=comparison_document_id,
                use_vision_ocr=use_vision_ocr,
            )

        if use_vision_ocr and is_docling_available():
            if self._docling_adapter is None:
                self._docling_adapter = DoclingOCRAdapter(llama_client=self.llama_client)
            ocr_adapter = self._docling_adapter
        elif use_vision_ocr and self.llama_client.health().get("status") == "online":
            ocr_adapter = VisionOCRAdapter(self.llama_client)
        else:
            ocr_adapter = NoOpOCRAdapter()

        ingestion_svc = DocumentIngestionService(self.db, ocr_adapter=ocr_adapter)
        base_doc_id = (document_id or paths[0].stem).strip().upper()
        merged_txns: List[Dict[str, Any]] = []
        base_meta: Dict[str, Any] = {}
        raw_texts: List[str] = []

        for page_idx, p in enumerate(paths, start=1):
            sub_id = f"{base_doc_id}_P{page_idx}"
            page_doc = ingestion_svc.process_file(p, document_id=sub_id)
            if page_idx == 1:
                base_meta = {
                    "document_type": page_doc.document_type,
                    "document_profile": page_doc.document_profile.value,
                    "account_reference": page_doc.account_reference,
                    "currency": page_doc.currency,
                    "statement_period": page_doc.statement_period,
                    "opening_balance": str(page_doc.opening_balance) if page_doc.opening_balance is not None else None,
                }
            # Prefer totals/closing balance from later pages when present
            for attr in (
                "reported_closing_balance",
                "reported_total_credits",
                "reported_total_debits",
                "reported_subtotal",
                "tax_rate_pct",
                "reported_tax_total",
                "reported_grand_total",
            ):
                val = getattr(page_doc, attr, None)
                if val is not None:
                    base_meta[attr] = str(val)

            for t in page_doc.transactions:
                td = t.model_dump(mode="json")
                orig_uid = td.get("row_uid") or td.get("transaction_id") or f"R{len(merged_txns)+1}"
                prefixed_uid = f"P{page_idx}_{orig_uid}"
                td["transaction_id"] = prefixed_uid
                td["row_uid"] = prefixed_uid
                td["document_id"] = base_doc_id
                td["source_page"] = page_idx
                merged_txns.append(td)
            raw_texts.append(f"--- Page {page_idx}: {p.name} ---")

        combined_payload = {
            "document_id": base_doc_id,
            "statement_id": base_doc_id,
            **base_meta,
            "source_filename": ", ".join(p.name for p in paths),
            "extraction_method": f"multi_page:{ocr_adapter.engine_name}",
            "transactions": merged_txns,
            "metadata": {"pages": [p.name for p in paths], "notes": raw_texts},
        }
        doc = ingestion_svc.ingest_dict(
            raw_payload=combined_payload,
            document_id=base_doc_id,
            extraction_method=combined_payload["extraction_method"],
            source_filename=combined_payload["source_filename"],
        )

        effective_profile = (
            "INCOME_EXPENDITURE_AUDIT"
            if (doc.document_type == "income_expenditure_statement" and profile_name == "BANK_STATEMENT_INTEGRITY")
            else profile_name
        )
        precomp = PrecomputationPipeline(self.db)
        run_sum, summary, analytics, findings = precomp.process_document(
            document_id=doc.document_id,
            profile_name=effective_profile,
            comparison_document_id=comparison_document_id,
        )
        ingest_info = {
            "document_id": doc.document_id,
            "version": doc.version,
            "transaction_count": len(doc.transactions),
            "extraction_method": doc.extraction_method,
            "extraction_status": doc.extraction_status.value,
            "data_quality_status": doc.data_quality_status.value,
            "ocr_engine": ocr_adapter.engine_name,
            "pages": len(paths),
        }
        return self._build_precomputation_payload(
            document_id=doc.document_id,
            profile_name=profile_name,
            run_summary=run_sum,
            summary=summary,
            analytics=analytics,
            findings=findings,
            ingest_info=ingest_info,
        )

    def process_existing(
        self,
        document_id: str,
        profile_name: str = "BANK_STATEMENT_INTEGRITY",
        comparison_document_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Re-run Stage-A precomputation & audit rules on an already-ingested document."""
        precomp = PrecomputationPipeline(self.db)
        run_sum, summary, analytics, findings = precomp.process_document(
            document_id=document_id,
            profile_name=profile_name,
            comparison_document_id=comparison_document_id,
        )
        return self._build_precomputation_payload(
            document_id=document_id,
            profile_name=profile_name,
            run_summary=run_sum,
            summary=summary,
            analytics=analytics,
            findings=findings,
        )

    def query_document(
        self,
        document_id: Optional[str],
        question: str,
        comparison_document_id: Optional[str] = None,
        use_llm: bool = True,
        temperature: float = 0.1,
        max_tokens: int = 1024,
    ) -> Dict[str, Any]:
        """
        Run Stage-B Evidence-Grounded Q&A:
          QueryRouter -> verified context_bundle -> AuditV4 (live llama-server) or MockLLMAdapter.
        """
        router = QueryRouter(self.db)
        health = self.llama_client.health() if use_llm else {"status": "offline"}
        llm_online = use_llm and health.get("status") == "online"

        intent_source = "deterministic_rules"
        intent_fn = None
        if llm_online:
            def _tracked_intent(q: str, doc_id: Optional[str], cmp_id: Optional[str]):
                nonlocal intent_source
                plan = self.llama_client.classify_intent(q, document_id=doc_id, comparison_document_id=cmp_id)
                if plan is not None:
                    intent_source = "ministral3_14b_intent"
                return plan

            intent_fn = _tracked_intent

        context_bundle = router.route_and_retrieve(
            user_question=question,
            document_id=document_id,
            comparison_document_id=comparison_document_id,
            intent_callable=intent_fn,
        )

        mode = "deterministic_mock"
        fallback_reason: Optional[str] = None
        telemetry: Dict[str, Any] = {}

        if use_llm:
            if llm_online:
                try:
                    model_fn, telemetry = self.llama_client.make_auditv4_callable(
                        temperature=temperature,
                        max_tokens=max_tokens,
                    )
                    adapter = AuditV4Adapter(model_callable=model_fn)
                    grounded = adapter.generate_grounded_answer(context_bundle)
                    mode = "auditv4_live"
                except Exception as exc:  # noqa: BLE001
                    fallback_reason = f"AuditV4 inference failed ({exc}); fell back to deterministic formatter."
                    grounded = MockLLMAdapter().generate_grounded_answer(context_bundle)
            else:
                fallback_reason = (
                    f"llama-server is {health.get('status')} ({health.get('detail')}); "
                    "served via deterministic formatter."
                )
                grounded = MockLLMAdapter().generate_grounded_answer(context_bundle)
        else:
            grounded = MockLLMAdapter().generate_grounded_answer(context_bundle)

        return {
            "grounded_answer": grounded.model_dump(mode="json"),
            "verified_context": context_bundle,
            "reasoning": telemetry.get("reasoning"),
            "usage": telemetry.get("usage") or {},
            "latency_ms": telemetry.get("latency_ms"),
            "model": telemetry.get("model"),
            "mode": mode,
            "intent_source": intent_source,
            "fallback_reason": fallback_reason,
        }

    def compare_documents(
        self,
        left_document_id: str,
        right_document_id: str,
        use_llm: bool = True,
    ) -> Dict[str, Any]:
        """Deterministically compare two stored documents with optional AuditV4 explanation."""
        return self.query_document(
            document_id=left_document_id,
            question=f"Compare {left_document_id} with {right_document_id}",
            comparison_document_id=right_document_id,
            use_llm=use_llm,
        )

    def direct_model_chat(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        image_data_url: Optional[str] = None,
        history: Optional[List[Dict[str, Any]]] = None,
        temperature: float = 0.2,
        max_tokens: int = 1536,
    ) -> Dict[str, Any]:
        """Run Ministral-3 8B AuditV4 directly on text and/or an image attachment."""
        sys_prompt = system_prompt.strip() if system_prompt and system_prompt.strip() else load_default_system_prompt()
        res = self.llama_client.chat_with_image(
            system_prompt=sys_prompt,
            user_text=prompt,
            image_data_url=image_data_url,
            history=history,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return {
            "answer": res.content,
            "reasoning": res.reasoning,
            "usage": res.usage,
            "latency_ms": res.latency_ms,
            "model": res.model,
        }

    _TAXONOMY_KEYWORDS = (
        "irac", "dpd", "npa", "provisioning shortfall", "dscr", "covenant",
        "technical default", "drawing power", "stock statement", "nostro", "mt950",
        "sofr", "revenue leakage", "basel", "cet1", "rwa", "ndtl", "crr", "slr",
        "alm", "maturity bucket", "smurfing", "structuring", "sar", "str", "ofac",
        "sanctions", "tbml", "segregation of duties", "sod", "dora", "itgc",
        "reg e", "regulation e", "provisional credit", "bcbs 239", "corep",
        "memorandum of changes", "moc", "lfar", "golden thread", "management response",
        "audit program", "sampling plan", "5c",
    )

    def run_zero_trust_qa(
        self,
        document_id: str,
        question: str,
        use_llm: bool = True,
        max_tokens: int = 2048,
    ) -> Dict[str, Any]:
        """Execute the 4-stage Zero-Trust Q&A pipeline for any stored document."""
        from querying.zero_trust_qa import ZeroTrustQAPipeline

        llm_fn = None
        if use_llm and self.llama_client.health().get("status") == "online":
            tok_budget = max(int(max_tokens or 2048), 2048)

            def _zt_llm(sys_p: str, usr_p: str, schema: Optional[Dict[str, Any]]) -> Dict[str, Any]:
                res = self.llama_client.chat(
                    messages=[{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}],
                    temperature=0.0,
                    max_tokens=tok_budget,
                    response_format=schema,
                )
                return {"content": res.content, "finish_reason": res.finish_reason}

            llm_fn = _zt_llm

        zt = ZeroTrustQAPipeline(db=self.db, llm_callable=llm_fn)
        zt_res = zt.ask(document_id=document_id, question=question)
        audit_run = self.audit_repo.get_current_audit_run(document_id) or {}
        return {
            "zt_res": zt_res,
            "audit_run": audit_run,
            "mode": "ministral3_14b_live" if llm_fn else "deterministic_only",
        }

    def chat_turn(
        self,
        prompt: str,
        document_id: Optional[str] = None,
        file_path: Optional[Path] = None,
        comparison_document_id: Optional[str] = None,
        profile_name: str = "BANK_STATEMENT_INTEGRITY",
        use_llm: bool = True,
    ) -> Dict[str, Any]:
        """
        Unified prompt-driven chat turn:
          1. If `file_path` is provided, ingests + runs Stage-A precomputation & stores in SQLite.
          2. Ensures `document_id` has stored Stage-A results if it exists in SQLite.
          3. Reroutes based on the user prompt:
             - 7-Domain Banking Audit (IRAC, DSCR, Reg E, Basel III, etc.) -> BankingAuditTaxonomyEngine
             - Document / Ledger / Reconciliation queries -> QueryRouter (stored SQLite data) -> 14B Answer
             - General BFSI chat (no doc) -> 14B Direct Chat
        """
        t_total = time.perf_counter()
        timings: Dict[str, int] = {}
        stage_a_payload: Optional[Dict[str, Any]] = None
        active_doc_id = document_id.strip() if document_id and document_id.strip() else None

        if file_path is not None:
            t_ing = time.perf_counter()
            stage_a_payload = self.ingest_and_process(
                file_path=Path(file_path),
                document_id=active_doc_id,
                profile_name=profile_name,
                comparison_document_id=comparison_document_id,
                use_vision_ocr=True,
            )
            active_doc_id = stage_a_payload["document_id"]
            timings["ingest_and_audit_ms"] = int((time.perf_counter() - t_ing) * 1000)
        elif active_doc_id and self.doc_repo.get_document(active_doc_id) is not None:
            if self.audit_repo.get_current_audit_run(active_doc_id) is None:
                t_proc = time.perf_counter()
                stage_a_payload = self.process_existing(
                    document_id=active_doc_id,
                    profile_name=profile_name,
                    comparison_document_id=comparison_document_id,
                )
                timings["audit_ms"] = int((time.perf_counter() - t_proc) * 1000)

        if active_doc_id:
            if comparison_document_id:
                t_q = time.perf_counter()
                q_res = self.query_document(
                    document_id=active_doc_id,
                    question=prompt,
                    comparison_document_id=comparison_document_id,
                    use_llm=use_llm,
                )
                timings["query_and_llm_ms"] = int((time.perf_counter() - t_q) * 1000)
                timings["total_ms"] = int((time.perf_counter() - t_total) * 1000)
                ga = q_res["grounded_answer"]
                return {
                    "route": f"Stored SQLite Engine ({ga.get('query_category')})",
                    "document_id": active_doc_id,
                    "answer": ga["answer"],
                    "result_status": ga["result_status"],
                    "answer_status": ga["answer_status"],
                    "mode": q_res["mode"],
                    "intent_source": q_res.get("intent_source", "deterministic_rules"),
                    "reasoning": q_res.get("reasoning"),
                    "stored_data": ga,
                    "stage_a": stage_a_payload,
                    "timings": timings,
                }

            t_q = time.perf_counter()
            out = self.run_zero_trust_qa(
                document_id=active_doc_id,
                question=prompt,
                use_llm=use_llm,
                max_tokens=2048,
            )
            zt_res = out["zt_res"]
            audit_run = out["audit_run"]
            bundle = zt_res["execution_bundle"]
            timings["query_and_llm_ms"] = int((time.perf_counter() - t_q) * 1000)
            timings["total_ms"] = int((time.perf_counter() - t_total) * 1000)
            stored_payload = {
                "verification_status": zt_res["verifier_status"],
                "query_plan": zt_res["planner"],
                "verified_execution_bundle": bundle,
                "matched_line_items": bundle.get("evidence_rows", []),
            }
            return {
                "route": f"Zero-Trust 4-Stage Engine ({zt_res['verifier_status']})",
                "document_id": active_doc_id,
                "answer": zt_res["answer"],
                "result_status": audit_run.get("overall_audit_status", "FAIL"),
                "answer_status": "NOT_IN_EVIDENCE" if zt_res["verifier_status"] == "NOT_IN_EVIDENCE" else "ANSWERED",
                "mode": out["mode"],
                "intent_source": "zero_trust_4stage",
                "verification_status": zt_res["verifier_status"],
                "verifier_status": zt_res["verifier_status"],
                "verifier_errors": zt_res["verifier_errors"],
                "qa_id": zt_res["qa_id"],
                "query_plan": zt_res["planner"],
                "verified_execution_bundle": bundle,
                "matched_line_items": bundle.get("evidence_rows", []),
                "reasoning": None,
                "stored_data": stored_payload,
                "stage_a": stage_a_payload,
                "timings": timings,
            }

        pl = prompt.lower()
        is_taxonomy = any(re.search(r"\b" + re.escape(k) + r"\b", pl) for k in self._TAXONOMY_KEYWORDS)

        if is_taxonomy:
            from domain_audit.taxonomy_router import BankingAuditTaxonomyEngine

            t_q = time.perf_counter()
            tax_engine = BankingAuditTaxonomyEngine(db=self.db, llama_client=self.llama_client)
            tax_res = tax_engine.analyze(
                question=prompt,
                context_text="",
                document_id=None,
                use_llm=use_llm,
            )
            timings["query_and_llm_ms"] = int((time.perf_counter() - t_q) * 1000)
            timings["total_ms"] = int((time.perf_counter() - t_total) * 1000)
            det = tax_res.get("deterministic_calculation") or {}
            return {
                "route": f"7-Domain Taxonomy ({tax_res['sub_domain']['name']})",
                "document_id": None,
                "answer": tax_res["answer"],
                "result_status": det.get("status", "COMPUTED" if det else "INFO"),
                "answer_status": "ANSWERED",
                "mode": tax_res["mode"],
                "intent_source": tax_res["routing_mode"],
                "reasoning": tax_res.get("reasoning"),
                "stored_data": det or tax_res.get("sub_domain"),
                "stage_a": stage_a_payload,
                "timings": timings,
            }

        # General BFSI chat when no document is attached
        if use_llm and self.llama_client.health().get("status") == "online":
            t_q = time.perf_counter()
            d_res = self.direct_model_chat(prompt=prompt)
            timings["query_and_llm_ms"] = int((time.perf_counter() - t_q) * 1000)
            timings["total_ms"] = int((time.perf_counter() - t_total) * 1000)
            return {
                "route": "Direct 14B BFSI Chat",
                "document_id": None,
                "answer": d_res["answer"],
                "result_status": "INFO",
                "answer_status": "ANSWERED",
                "mode": "ministral3_14b_live",
                "intent_source": "direct_chat",
                "reasoning": d_res.get("reasoning"),
                "stored_data": {},
                "stage_a": None,
                "timings": timings,
            }

        timings["total_ms"] = int((time.perf_counter() - t_total) * 1000)
        return {
            "route": "No Document Attached",
            "document_id": None,
            "answer": "Please upload or select a financial document in the chat bar, or ask a 7-domain banking audit question.",
            "result_status": "NOT_RUN",
            "answer_status": "CLARIFICATION_REQUIRED",
            "mode": "deterministic_mock",
            "intent_source": "deterministic_rules",
            "reasoning": None,
            "stored_data": {},
            "stage_a": None,
            "timings": timings,
        }

    def list_documents_enriched(self) -> List[Dict[str, Any]]:
        """List all stored documents enriched with their latest audit status and summary stats."""
        docs = self.doc_repo.list_documents()
        enriched: List[Dict[str, Any]] = []
        for d in docs:
            doc_id = d["document_id"]
            run = self.audit_repo.get_current_audit_run(doc_id)
            summary = self.fin_repo.get_current_summary(doc_id)
            enriched.append(
                {
                    **d,
                    "overall_audit_status": run["overall_audit_status"] if run else "NOT_RUN",
                    "profile_name": run["profile_name"] if run else None,
                    "status_counts": run["status_counts"] if run else {},
                    "transaction_count": summary["transaction_count"] if summary else len(self.txn_repo.get_transactions(doc_id)),
                    "closing_balance_variance": summary["closing_balance_variance"] if summary else None,
                    "calculated_closing_balance": summary["calculated_closing_balance"] if summary else None,
                    "reported_closing_balance": summary["reported_closing_balance"] if summary else None,
                }
            )
        return enriched


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Unified BFSI Audit + AuditV4 Pipeline Runner")
    parser.add_argument("--input", required=True, help="Path to statement file (JSON, CSV, PDF, or Image)")
    parser.add_argument("--document-id", default=None, help="Optional document_id override")
    parser.add_argument("--profile", default="BANK_STATEMENT_INTEGRITY", help="Audit profile name")
    parser.add_argument("--question", default=None, help="Optional Stage-B question to ask after auditing")
    parser.add_argument("--no-llm", action="store_true", help="Force deterministic MockLLMAdapter even if server is online")
    args = parser.parse_args(argv)

    pipeline = BFSIAuditPipeline()
    audit_res = pipeline.ingest_and_process(
        file_path=Path(args.input),
        document_id=args.document_id,
        profile_name=args.profile,
    )
    output: Dict[str, Any] = {"stage_a": audit_res}
    if args.question:
        output["stage_b"] = pipeline.query_document(
            document_id=audit_res["document_id"],
            question=args.question,
            use_llm=not args.no_llm,
        )

    print(json.dumps(output, indent=2, ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
