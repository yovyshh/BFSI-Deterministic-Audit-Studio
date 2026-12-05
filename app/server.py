"""
FastAPI Backend + Managed llama-server Runtime for BFSI Audit Studio.

Exposes:
  - Interactive Web UI at `/`
  - Pipeline endpoints for sample ingestion, file upload, Stage-A re-audit,
    Stage-B evidence-grounded Q&A, cross-document comparison, and JSON report export
  - Direct Ministral-3 8B AuditV4 multimodal inference + llama-server start/stop controls
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from audit.audit_profiles import AUDIT_PROFILES
from config import DATA_DIR, DEFAULT_DB_PATH, ENGINE_NAME, ENGINE_VERSION, PROJECT_ROOT, SAMPLES_DIR
from domain_audit.taxonomy_router import TAXONOMY_CATALOG, BankingAuditTaxonomyEngine
from integrations.llama_server_client import (
    DEFAULT_CHAT_TEMPLATE_PATH,
    DEFAULT_LLAMA_SERVER_BIN,
    DEFAULT_LLAMA_SERVER_URL,
    DEFAULT_MMPROJ_PATH,
    DEFAULT_MODEL_PATH,
    LlamaServerClient,
    load_default_system_prompt,
)
from pipeline.runner import BFSIAuditPipeline
from storage.database import DatabaseManager

STATIC_DIR: Path = Path(__file__).resolve().parent / "static"
UPLOADS_DIR: Path = DATA_DIR / "uploads"
EVAL_IMAGES_DIR: Path = PROJECT_ROOT.parent / "Validation_check" / "banking_slm_evaluation" / "images"


class LlamaServerManager:
    """Manages an optional local `llama-server.exe` child process on 127.0.0.1:8081."""

    def __init__(self, client: Optional[LlamaServerClient] = None) -> None:
        self.client = client or LlamaServerClient()
        self.process: Optional[subprocess.Popen[Any]] = None
        self.log_path: Path = DATA_DIR / "llama_server.log"

    def status(self) -> Dict[str, Any]:
        health = self.client.health(timeout=2.0)
        managed_alive = self.process is not None and self.process.poll() is None
        return {
            **health,
            "url": self.client.base_url,
            "managed_pid": self.process.pid if managed_alive else None,
            "binary_exists": Path(DEFAULT_LLAMA_SERVER_BIN).exists(),
            "model_exists": DEFAULT_MODEL_PATH.exists(),
            "mmproj_exists": DEFAULT_MMPROJ_PATH.exists(),
            "model_name": DEFAULT_MODEL_PATH.name,
            "mmproj_name": DEFAULT_MMPROJ_PATH.name,
        }

    def start(self) -> Dict[str, Any]:
        current = self.status()
        if current["status"] in {"online", "loading"}:
            return {"started": False, "message": f"llama-server is already {current['status']}.", **current}

        bin_path = Path(DEFAULT_LLAMA_SERVER_BIN)
        if not bin_path.exists():
            raise FileNotFoundError(f"llama-server binary not found: {bin_path}")
        if not DEFAULT_MODEL_PATH.exists():
            raise FileNotFoundError(f"GGUF model not found: {DEFAULT_MODEL_PATH}")

        parsed = urlparse(self.client.base_url)
        host = parsed.hostname or "127.0.0.1"
        port = str(parsed.port or 8081)

        cmd: List[str] = [
            str(bin_path),
            "-m",
            str(DEFAULT_MODEL_PATH),
            "--host",
            host,
            "--port",
            port,
            "--ctx-size",
            "8192",
            "--fit",
            "on",
            "-fa",
            "on",
            "-ctk",
            "q8_0",
            "-ctv",
            "q8_0",
        ]
        if DEFAULT_MMPROJ_PATH.exists():
            cmd.extend(["--mmproj", str(DEFAULT_MMPROJ_PATH)])
        if DEFAULT_CHAT_TEMPLATE_PATH.exists():
            cmd.extend(["--jinja", "--chat-template-file", str(DEFAULT_CHAT_TEMPLATE_PATH)])

        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        log_fh = self.log_path.open("a", encoding="utf-8")
        creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        self.process = subprocess.Popen(
            cmd,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            creationflags=creation_flags,
        )
        return {
            "started": True,
            "message": "llama-server launch initiated; loading model weights onto GPU.",
            **self.status(),
        }

    def stop(self) -> Dict[str, Any]:
        if self.process is None or self.process.poll() is not None:
            self.process = None
            return {"stopped": False, "message": "No managed llama-server process is running.", **self.status()}

        self.process.terminate()
        try:
            self.process.wait(timeout=8)
        except subprocess.TimeoutExpired:
            self.process.kill()
        self.process = None
        return {"stopped": True, "message": "Managed llama-server stopped.", **self.status()}


class RunSampleRequest(BaseModel):
    filename: str
    document_id: Optional[str] = None
    profile: str = "BANK_STATEMENT_INTEGRITY"
    compare_with: Optional[str] = None
    use_vision_ocr: bool = True


class ProcessDocRequest(BaseModel):
    profile: str = "BANK_STATEMENT_INTEGRITY"
    compare_with: Optional[str] = None


class QueryRequest(BaseModel):
    document_id: Optional[str] = None
    question: str = Field(..., min_length=1)
    compare_with: Optional[str] = None
    use_llm: bool = True
    temperature: float = 0.1
    max_tokens: int = 1024


class CompareRequest(BaseModel):
    left_document_id: str
    right_document_id: str
    use_llm: bool = True


class ModelChatRequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    system_prompt: Optional[str] = None
    image_data_url: Optional[str] = None
    history: Optional[List[Dict[str, Any]]] = None
    temperature: float = 0.2
    max_tokens: int = 1536


class TaxonomyAnalyzeRequest(BaseModel):
    question: str = Field(..., min_length=1)
    context_text: str = ""
    document_id: Optional[str] = None
    domain_hint: Optional[str] = None
    region: str = "AUTO"
    use_llm: bool = True


class ApproveExtractionRow(BaseModel):
    row_uid: str
    description: Optional[str] = None
    amount: Optional[str] = None
    debit: Optional[str] = None
    credit: Optional[str] = None
    is_blank_amount: bool = False


class ApproveExtractionRequest(BaseModel):
    currency: Optional[str] = None
    reported_total_debits: Optional[str] = None
    reported_total_credits: Optional[str] = None
    reported_closing_balance: Optional[str] = None
    transactions: List[ApproveExtractionRow] = Field(default_factory=list)


def _safe_child_path(base_dir: Path, filename: str) -> Path:
    resolved_base = base_dir.resolve()
    candidate = (resolved_base / filename).resolve()
    if resolved_base not in candidate.parents or not candidate.is_file():
        raise HTTPException(status_code=404, detail=f"File not found: {filename}")
    return candidate


def create_app(
    db_path: Optional[Path] = None,
    llama_url: str = DEFAULT_LLAMA_SERVER_URL,
) -> FastAPI:
    """Application factory so tests can inject an isolated SQLite DB cleanly."""
    db = DatabaseManager(db_path or DEFAULT_DB_PATH)
    llama_client = LlamaServerClient(base_url=llama_url)
    pipeline = BFSIAuditPipeline(db=db, llama_client=llama_client)
    taxonomy_engine = BankingAuditTaxonomyEngine(db=db, llama_client=llama_client)
    runtime_mgr = LlamaServerManager(client=llama_client)

    application = FastAPI(title=ENGINE_NAME, version=ENGINE_VERSION)
    if STATIC_DIR.exists():
        application.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @application.get("/", response_class=HTMLResponse)
    def serve_ui() -> HTMLResponse:
        index_path = STATIC_DIR / "index.html"
        if not index_path.exists():
            return HTMLResponse("<h1>BFSI Audit Studio UI not found.</h1>", status_code=404)
        return HTMLResponse(index_path.read_text(encoding="utf-8"))

    @application.get("/api/status")
    def get_status() -> Dict[str, Any]:
        samples = (
            sorted(p.name for p in SAMPLES_DIR.iterdir() if p.is_file())
            if SAMPLES_DIR.exists()
            else []
        )
        eval_images = (
            sorted(p.name for p in EVAL_IMAGES_DIR.iterdir() if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"})
            if EVAL_IMAGES_DIR.exists()
            else []
        )
        docs = pipeline.list_documents_enriched()
        return {
            "engine": {"name": ENGINE_NAME, "version": ENGINE_VERSION},
            "db_path": str(db.db_path),
            "document_count": len(docs),
            "profiles": sorted(AUDIT_PROFILES.keys()),
            "samples": samples,
            "eval_images": eval_images,
            "default_system_prompt": load_default_system_prompt(),
            "llama_server": runtime_mgr.status(),
        }

    @application.post("/api/model/start")
    def start_model() -> Dict[str, Any]:
        try:
            return runtime_mgr.start()
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @application.post("/api/model/stop")
    def stop_model() -> Dict[str, Any]:
        return runtime_mgr.stop()

    @application.get("/api/documents")
    def list_documents() -> Dict[str, Any]:
        return {"documents": pipeline.list_documents_enriched()}

    @application.post("/api/pipeline/run-sample")
    def run_sample(req: RunSampleRequest) -> Dict[str, Any]:
        sample_path = _safe_child_path(SAMPLES_DIR, req.filename)
        try:
            return pipeline.ingest_and_process(
                file_path=sample_path,
                document_id=req.document_id or None,
                profile_name=req.profile,
                comparison_document_id=req.compare_with or None,
                use_vision_ocr=req.use_vision_ocr,
            )
        except KeyError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @application.post("/api/pipeline/upload")
    async def upload_and_run(
        file: UploadFile = File(...),
        document_id: Optional[str] = Form(default=None),
        profile: str = Form(default="BANK_STATEMENT_INTEGRITY"),
        compare_with: Optional[str] = Form(default=None),
        use_vision_ocr: bool = Form(default=True),
    ) -> Dict[str, Any]:
        if not file.filename:
            raise HTTPException(status_code=400, detail="Missing uploaded filename.")
        safe_name = Path(file.filename).name
        UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
        dest = UPLOADS_DIR / safe_name
        content = await file.read()
        dest.write_bytes(content)

        try:
            return pipeline.ingest_and_process(
                file_path=dest,
                document_id=document_id.strip() if document_id and document_id.strip() else None,
                profile_name=profile,
                comparison_document_id=compare_with.strip() if compare_with and compare_with.strip() else None,
                use_vision_ocr=use_vision_ocr,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @application.post("/api/documents/{document_id}/process")
    def process_document(document_id: str, req: ProcessDocRequest) -> Dict[str, Any]:
        try:
            return pipeline.process_existing(
                document_id=document_id,
                profile_name=req.profile,
                comparison_document_id=req.compare_with or None,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @application.get("/api/documents/{document_id}/detail")
    def document_detail(document_id: str) -> Dict[str, Any]:
        try:
            return pipeline.report_builder.build_report(document_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @application.get("/api/documents/{document_id}/review")
    def review_document_extraction(document_id: str) -> Dict[str, Any]:
        doc = pipeline.doc_repo.get_document(document_id)
        if doc is None:
            raise HTTPException(status_code=404, detail=f"Document '{document_id}' not found.")
        run = pipeline.audit_repo.get_current_audit_run(document_id) or {}
        rows = [
            {
                "row_uid": t.row_uid or t.transaction_id,
                "sl_no": t.sl_no,
                "section": t.section,
                "date": t.date,
                "description": t.description,
                "amount": str(t.amount) if t.amount is not None else None,
                "debit": str(t.debit) if t.debit is not None else None,
                "credit": str(t.credit) if t.credit is not None else None,
                "is_blank_amount": t.is_blank_amount,
                "raw_amount_text": t.raw_amount_text,
                "source_bbox": t.source_bbox,
                "normalization_warnings": t.normalization_warnings,
            }
            for t in doc.transactions
        ]
        return {
            "document_id": doc.document_id,
            "version": doc.version,
            "processing_status": doc.processing_status.value,
            "extraction_status": doc.extraction_status.value,
            "data_quality_status": doc.data_quality_status.value,
            "currency": doc.currency,
            "reported_total_debits": str(doc.reported_total_debits) if doc.reported_total_debits is not None else None,
            "reported_total_credits": str(doc.reported_total_credits) if doc.reported_total_credits is not None else None,
            "reported_closing_balance": str(doc.reported_closing_balance) if doc.reported_closing_balance is not None else None,
            "validation_issues": run.get("validation_issues", []),
            "transactions": rows,
        }

    @application.post("/api/documents/{document_id}/approve-extraction")
    def approve_document_extraction(document_id: str, req: ApproveExtractionRequest) -> Dict[str, Any]:
        from ingestion.document_ingestion import DocumentIngestionService
        from schemas.normalizer import normalize_amount

        doc = pipeline.doc_repo.get_document(document_id)
        if doc is None:
            raise HTTPException(status_code=404, detail=f"Document '{document_id}' not found.")

        edits_by_uid = {r.row_uid: r for r in req.transactions}
        updated_txns: List[Dict[str, Any]] = []
        for t in doc.transactions:
            uid = t.row_uid or t.transaction_id
            td = t.model_dump(mode="json")
            ed = edits_by_uid.get(uid)
            if ed is not None:
                if ed.description is not None:
                    td["description"] = ed.description
                td["is_blank_amount"] = bool(ed.is_blank_amount)
                if ed.is_blank_amount:
                    td["amount"] = None
                    td["debit"] = None
                    td["credit"] = None
                    td["raw_amount_text"] = None
                else:
                    if ed.amount is not None:
                        norm = normalize_amount(ed.amount)
                        td["amount"] = str(norm.value) if norm.value is not None else None
                        td["raw_amount_text"] = ed.amount
                        if td.get("section") in {"SCHEDULE", "LINE_ITEM", "EXPENDITURE", "DEBIT", "OTHER"}:
                            td["debit"] = td["amount"]
                    if ed.debit is not None:
                        nd = normalize_amount(ed.debit)
                        td["debit"] = str(nd.value) if nd.value is not None else None
                    if ed.credit is not None:
                        nc = normalize_amount(ed.credit)
                        td["credit"] = str(nc.value) if nc.value is not None else None
                td["normalization_warnings"] = []
                td["extraction_confidence"] = 1.0
                td["extraction_method"] = f"{t.extraction_method}:hitl_approved"
            updated_txns.append(td)

        def _norm_opt(val: Optional[str]) -> Optional[str]:
            if val is None or str(val).strip() == "":
                return None
            n = normalize_amount(val)
            return str(n.value) if n.value is not None else None

        new_payload = {
            "document_id": doc.document_id,
            "statement_id": doc.statement_id,
            "document_type": doc.document_type,
            "document_profile": doc.document_profile.value,
            "account_reference": doc.account_reference,
            "currency": (req.currency or doc.currency or "INR").strip().upper(),
            "statement_period": doc.statement_period,
            "opening_balance": str(doc.opening_balance) if doc.opening_balance is not None else None,
            "reported_closing_balance": _norm_opt(req.reported_closing_balance) or (str(doc.reported_closing_balance) if doc.reported_closing_balance is not None else None),
            "reported_total_debits": _norm_opt(req.reported_total_debits) or (str(doc.reported_total_debits) if doc.reported_total_debits is not None else None),
            "reported_total_credits": _norm_opt(req.reported_total_credits) or (str(doc.reported_total_credits) if doc.reported_total_credits is not None else None),
            "extraction_method": f"{doc.extraction_method}:hitl_approved",
            "source_filename": doc.source_filename,
            "transactions": updated_txns,
        }
        DocumentIngestionService(db).ingest_dict(
            raw_payload=new_payload,
            document_id=doc.document_id,
            extraction_method=new_payload["extraction_method"],
            source_filename=doc.source_filename,
            invalidation_reason="HITL inline extraction approval",
        )
        return pipeline.process_existing(document_id=doc.document_id)

    @application.get("/api/documents/{document_id}/report")
    def download_report(document_id: str) -> JSONResponse:
        try:
            report = pipeline.report_builder.build_report(document_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return JSONResponse(
            content=report,
            headers={"Content-Disposition": f'attachment; filename="{document_id}_audit_report.json"'},
        )

    @application.post("/api/query")
    def run_query(req: QueryRequest) -> Dict[str, Any]:
        try:
            if req.document_id and not req.compare_with:
                out = pipeline.run_zero_trust_qa(
                    document_id=req.document_id,
                    question=req.question,
                    use_llm=req.use_llm,
                    max_tokens=max(req.max_tokens, 2048),
                )
                zt_res = out["zt_res"]
                audit_run = out["audit_run"]
                bundle = zt_res["execution_bundle"]
                return {
                    "qa_id": zt_res["qa_id"],
                    "verification_status": zt_res["verifier_status"],
                    "verifier_status": zt_res["verifier_status"],
                    "verifier_errors": zt_res["verifier_errors"],
                    "query_plan": zt_res["planner"],
                    "verified_execution_bundle": bundle,
                    "execution_bundle": bundle,
                    "matched_line_items": bundle.get("evidence_rows", []),
                    "mode": out["mode"],
                    "intent_source": "zero_trust_4stage",
                    "grounded_answer": {
                        "question": req.question,
                        "query_category": "ZERO_TRUST_4STAGE",
                        "result_status": audit_run.get("overall_audit_status", "FAIL"),
                        "answer_status": "NOT_IN_EVIDENCE" if zt_res["verifier_status"] == "NOT_IN_EVIDENCE" else "ANSWERED",
                        "answer": zt_res["answer"],
                        "source_documents": [req.document_id],
                        "evidence_references": bundle.get("source_row_uids", []),
                        "limitations": zt_res["verifier_errors"],
                        "is_hypothetical": False,
                    },
                }

            return pipeline.query_document(
                document_id=req.document_id,
                question=req.question,
                comparison_document_id=req.compare_with or None,
                use_llm=req.use_llm,
                temperature=req.temperature,
                max_tokens=req.max_tokens,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @application.post("/api/compare")
    def run_compare(req: CompareRequest) -> Dict[str, Any]:
        try:
            return pipeline.compare_documents(
                left_document_id=req.left_document_id,
                right_document_id=req.right_document_id,
                use_llm=req.use_llm,
            )
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @application.post("/api/model/chat")
    def model_chat(req: ModelChatRequest) -> Dict[str, Any]:
        if runtime_mgr.status()["status"] != "online":
            raise HTTPException(
                status_code=503,
                detail="llama-server is not online. Click 'Start Model' in the header or start llama-server on port 8081.",
            )
        try:
            return pipeline.direct_model_chat(
                prompt=req.prompt,
                system_prompt=req.system_prompt,
                image_data_url=req.image_data_url,
                history=req.history,
                temperature=req.temperature,
                max_tokens=req.max_tokens,
            )
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @application.get("/api/eval-images/{filename}")
    def get_eval_image(filename: str) -> FileResponse:
        if not EVAL_IMAGES_DIR.exists():
            raise HTTPException(status_code=404, detail="Evaluation images folder not available.")
        img_path = _safe_child_path(EVAL_IMAGES_DIR, filename)
        return FileResponse(str(img_path))

    @application.get("/api/taxonomy/catalog")
    def taxonomy_catalog() -> Dict[str, Any]:
        return {"domains": TAXONOMY_CATALOG}

    @application.post("/api/taxonomy/analyze")
    def taxonomy_analyze(req: TaxonomyAnalyzeRequest) -> Dict[str, Any]:
        try:
            return taxonomy_engine.analyze(
                question=req.question,
                context_text=req.context_text,
                document_id=req.document_id or None,
                domain_hint=req.domain_hint or None,
                region=req.region,
                use_llm=req.use_llm,
            )
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @application.get("/api/qa/logs")
    def get_qa_logs(document_id: Optional[str] = None, limit: int = 25) -> Dict[str, Any]:
        return {"logs": pipeline.audit_repo.get_qa_audit_logs(document_id=document_id, limit=limit)}

    @application.post("/api/qa/zero-trust")
    def zero_trust_qa(req: QueryRequest) -> Dict[str, Any]:
        if not req.document_id:
            raise HTTPException(status_code=400, detail="document_id is required.")
        from querying.zero_trust_qa import ZeroTrustQAPipeline

        llm_fn = None
        if req.use_llm and llama_client.health().get("status") == "online":
            tok_budget = max(req.max_tokens, 2048)

            def _llm_call(sys_p: str, usr_p: str, schema: Optional[Dict[str, Any]]) -> Dict[str, Any]:
                res = llama_client.chat(
                    messages=[{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}],
                    temperature=0.0,
                    max_tokens=tok_budget,
                    response_format=schema,
                )
                return {"content": res.content, "finish_reason": res.finish_reason}
            llm_fn = _llm_call

        zt = ZeroTrustQAPipeline(db=db, llm_callable=llm_fn)
        try:
            return zt.ask(document_id=req.document_id, question=req.question)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @application.post("/api/chat")
    async def unified_chat(
        prompt: str = Form(...),
        document_id: Optional[str] = Form(default=None),
        compare_with: Optional[str] = Form(default=None),
        profile: str = Form(default="BANK_STATEMENT_INTEGRITY"),
        use_llm: bool = Form(default=True),
        file: Optional[UploadFile] = File(default=None),
        files: Optional[List[UploadFile]] = File(default=None),
    ) -> Dict[str, Any]:
        saved_paths: List[Path] = []
        raw_uploads = [u for u in ([file, *(files or [])]) if u is not None and u.filename]
        seen_names = set()
        for up in raw_uploads:
            safe_name = Path(up.filename).name
            if safe_name in seen_names and len(raw_uploads) > 1:
                continue
            seen_names.add(safe_name)
            UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
            dest = UPLOADS_DIR / safe_name
            dest.write_bytes(await up.read())
            saved_paths.append(dest)
        try:
            if len(saved_paths) > 1:
                stage_a = pipeline.ingest_and_process_multi(
                    file_paths=saved_paths,
                    document_id=document_id,
                    profile_name=profile,
                    comparison_document_id=compare_with or None,
                    use_vision_ocr=True,
                )
                return pipeline.chat_turn(
                    prompt=prompt,
                    document_id=stage_a["document_id"],
                    file_path=None,
                    comparison_document_id=compare_with or None,
                    profile_name=profile,
                    use_llm=use_llm,
                )
            return pipeline.chat_turn(
                prompt=prompt,
                document_id=document_id,
                file_path=saved_paths[0] if saved_paths else None,
                comparison_document_id=compare_with or None,
                profile_name=profile,
                use_llm=use_llm,
            )
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @application.post("/api/chat/stream")
    async def unified_chat_stream(
        prompt: str = Form(...),
        document_id: Optional[str] = Form(default=None),
        use_llm: bool = Form(default=True),
        file: Optional[UploadFile] = File(default=None),
        files: Optional[List[UploadFile]] = File(default=None),
    ) -> StreamingResponse:
        saved_paths: List[Path] = []
        raw_uploads = [u for u in ([file, *(files or [])]) if u is not None and u.filename]
        seen_names = set()
        for up in raw_uploads:
            safe_name = Path(up.filename).name
            if safe_name in seen_names and len(raw_uploads) > 1:
                continue
            seen_names.add(safe_name)
            UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
            dest = UPLOADS_DIR / safe_name
            dest.write_bytes(await up.read())
            saved_paths.append(dest)
        saved_path: Optional[Path] = saved_paths[0] if len(saved_paths) == 1 else None

        def _sse(event: str, payload: Dict[str, Any]) -> str:
            return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"

        _PLAYGROUND_SYSTEM_PROMPT = (
            "You are BFSI Audit Studio, an expert financial & regulatory audit assistant powered by Ministral 3 14B.\n"
            "You are given VERIFIED deterministic outputs from our Python Decimal audit engine and SQLite Knowledge Store "
            "(document metadata, financial summary, deterministic audit findings, and extracted line items).\n\n"
            "Guidelines:\n"
            "1. Respond naturally, clearly, and professionally like ChatGPT — use clean Markdown headings, "
            "concise paragraphs, bulleted/numbered findings, and well-aligned Markdown tables.\n"
            "2. Use ONLY the numbers, amounts, dates, and statuses present in the provided verified engine data and extracted rows. "
            "Never invent or guess missing figures.\n"
            "3. Clearly state the audit/reconciliation verdict, highlight key financial figures and any discrepancies, "
            "and directly answer every part of the user's question."
        )

        def _detect_pasted_financial_table(text: str) -> bool:
            if not text or len(text) < 40:
                return False
            lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
            pipe_lines = [ln for ln in lines if ln.startswith("|") and ln.count("|") >= 2]
            if len(pipe_lines) >= 3:
                return True
            if any(re.match(r"^\|[\s:|\-]+\|?$", ln) for ln in lines) and len(pipe_lines) >= 2:
                return True
            low = text.lower()
            has_stmt_hdr = any(
                k in low for k in ("opening balance", "closing balance", "total debits", "total credits", "grand total")
            )
            money_hits = re.findall(r"(?:₹|\$|€|£)\s*\d[\d,]*(?:\.\d{2})?|\b\d{1,3}(?:,\d{2,3})+\.\d{2}\b", text)
            return has_stmt_hdr and len(money_hits) >= 2

        def _split_pasted_statement_and_question(text: str) -> tuple[str, str]:
            """Separate pasted statement/table lines from the user's actual audit question."""
            stmt_lines: List[str] = []
            q_lines: List[str] = []
            in_table = False
            stmt_meta_re = re.compile(
                r"^(?:#{1,4}\s+|[-*]\s*\*\*(?:account|currency|period|opening|closing|statement|bank|total)|"
                r"(?:account|currency|statement\s+period|opening\s+balance|closing\s+balance|reported\s+total)\s*[:|])",
                flags=re.IGNORECASE,
            )
            for raw_ln in text.splitlines():
                st = raw_ln.strip()
                if not st:
                    if in_table:
                        in_table = False
                    continue
                if st.startswith("|") and st.count("|") >= 2:
                    in_table = True
                    stmt_lines.append(raw_ln)
                elif stmt_meta_re.match(st):
                    stmt_lines.append(raw_ln)
                else:
                    q_lines.append(st)
            stmt_md = "\n".join(stmt_lines).strip() or text
            user_q = " ".join(q_lines).strip()
            return stmt_md, user_q

        def _event_gen():
            import time as _time
            import uuid as _uuid

            active_doc_id = document_id.strip() if document_id and document_id.strip() else None
            stage_a_payload: Optional[Dict[str, Any]] = None
            effective_prompt = prompt
            try:
                effective_path = saved_path
                if effective_path is None and active_doc_id is None and _detect_pasted_financial_table(prompt):
                    stmt_md, extracted_q = _split_pasted_statement_and_question(prompt)
                    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
                    pasted_id = f"PASTED_{_uuid.uuid4().hex[:6].upper()}"
                    effective_path = UPLOADS_DIR / f"{pasted_id}.md"
                    effective_path.write_text(stmt_md, encoding="utf-8")
                    effective_prompt = extracted_q or "Summarize the deterministic audit findings and reconciliation status of this statement."
                    yield _sse("status", {"message": "Detected pasted financial table — ingesting into SQLite..."})

                if len(saved_paths) > 1:
                    yield _sse("status", {"message": f"Extracting & merging {len(saved_paths)} pages..."})
                    stage_a_payload = pipeline.ingest_and_process_multi(
                        file_paths=saved_paths,
                        document_id=active_doc_id,
                        use_vision_ocr=True,
                    )
                    active_doc_id = stage_a_payload["document_id"]
                    yield _sse("meta", {"document_id": active_doc_id, "stage_a": stage_a_payload})
                elif effective_path is not None:
                    yield _sse("status", {"message": f"Extracting & auditing {effective_path.name}..."})
                    stage_a_payload = pipeline.ingest_and_process(
                        file_path=effective_path,
                        document_id=active_doc_id,
                        use_vision_ocr=True,
                    )
                    active_doc_id = stage_a_payload["document_id"]
                    yield _sse("meta", {"document_id": active_doc_id, "stage_a": stage_a_payload})
                elif active_doc_id and pipeline.doc_repo.get_document(active_doc_id) is not None:
                    if pipeline.audit_repo.get_current_audit_run(active_doc_id) is None:
                        yield _sse("status", {"message": f"Running deterministic audit on {active_doc_id}..."})
                        stage_a_payload = pipeline.process_existing(document_id=active_doc_id)

                online = use_llm and llama_client.health().get("status") == "online"
                messages: List[Dict[str, Any]]
                stored_payload: Dict[str, Any] = {}
                result_status: Optional[str] = None

                if active_doc_id:
                    from querying.zero_trust_qa import (
                        VerifiedExecutionBundle,
                        ZeroTrustQAPipeline,
                        ZeroTrustQueryPlan,
                        build_deterministic_fallback_report,
                        check_extraction_gate,
                        execute_query_plan,
                        render_markdown_from_bundle,
                        validate_query_plan,
                        verify_generated_prose,
                    )

                    doc = pipeline.doc_repo.get_document(active_doc_id)
                    if doc is None:
                        yield _sse("error", {"message": f"Document '{active_doc_id}' not found."})
                        return
                    summary = pipeline.fin_repo.get_current_summary(active_doc_id) or {}
                    audit_run = pipeline.audit_repo.get_current_audit_run(active_doc_id) or {}
                    findings = pipeline.audit_repo.get_current_findings(active_doc_id)
                    run_id = audit_run.get("audit_run_id")
                    result_status = audit_run.get("overall_audit_status", "REVIEW")

                    gate_errors = check_extraction_gate(doc, findings)
                    if gate_errors:
                        gate_bundle = VerifiedExecutionBundle(
                            document_id=doc.document_id,
                            document_profile=doc.document_profile.value,
                            feasibility="NOT_IN_EVIDENCE",
                            missing_evidence=gate_errors,
                        )
                        gate_plan = ZeroTrustQueryPlan(feasibility="NOT_IN_EVIDENCE", missing_evidence=gate_errors)
                        gate_md = build_deterministic_fallback_report(gate_bundle, findings)
                        ZeroTrustQAPipeline(db=db).audit_repo.log_qa_audit(
                            qa_id=f"QA-{_uuid.uuid4().hex[:10]}",
                            run_id=run_id,
                            document_id=active_doc_id,
                            question=effective_prompt,
                            planner_json=gate_plan.model_dump(mode="json"),
                            execution_bundle_json=gate_bundle.model_dump(mode="json"),
                            verifier_status="NOT_IN_EVIDENCE",
                            verifier_errors=gate_errors,
                            model_name="deterministic_only",
                        )
                        yield _sse("delta", {"delta": gate_md})
                        yield _sse("done", {
                            "document_id": active_doc_id,
                            "result_status": result_status,
                            "verification_status": "NOT_IN_EVIDENCE",
                            "verifier_errors": gate_errors,
                            "answer": gate_md,
                            "stored_data": {
                                "verification_status": "NOT_IN_EVIDENCE",
                                "verifier_errors": gate_errors,
                                "query_plan": gate_plan.model_dump(mode="json"),
                                "verified_execution_bundle": gate_bundle.model_dump(mode="json"),
                                "matched_line_items": [],
                            },
                            "stage_a": stage_a_payload,
                        })
                        return

                    llm_fn = None
                    if online:
                        def _zt_llm(sys_p: str, usr_p: str, schema: Optional[Dict[str, Any]]) -> Dict[str, Any]:
                            res = llama_client.chat(
                                messages=[{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}],
                                temperature=0.0,
                                max_tokens=2048,
                                response_format=schema,
                            )
                            return {"content": res.content, "finish_reason": res.finish_reason}
                        llm_fn = _zt_llm

                    from querying.policy_and_units import extract_policy_context

                    policy_ctx = extract_policy_context(effective_prompt, doc, llm_callable=None)
                    zt = ZeroTrustQAPipeline(db=db, llm_callable=llm_fn)
                    yield _sse("status", {"message": "Planning deterministic query (json_schema)..."})
                    plan = None
                    try:
                        plan = zt._plan_with_llm(effective_prompt, doc, summary, findings, policy_ctx=policy_ctx)
                    except Exception:
                        plan = None
                    if plan is None:
                        plan = zt._fallback_plan(effective_prompt, doc, findings)

                    val_errors = validate_query_plan(plan, doc, summary, question=effective_prompt)
                    if val_errors and llm_fn is not None:
                        try:
                            repaired = zt._plan_with_llm(effective_prompt, doc, summary, findings, repair_error="; ".join(val_errors), policy_ctx=policy_ctx)
                            if repaired is not None:
                                plan = repaired
                                val_errors = validate_query_plan(plan, doc, summary, question=effective_prompt)
                        except Exception as exc:
                            val_errors.append(str(exc))

                    if val_errors:
                        bundle = VerifiedExecutionBundle(
                            document_id=doc.document_id,
                            document_profile=doc.document_profile.value,
                            feasibility="NOT_IN_EVIDENCE" if plan.feasibility == "NOT_IN_EVIDENCE" else "ANSWERABLE",
                            missing_evidence=val_errors,
                            policy_parameters=[p.model_dump() for p in policy_ctx.parameters],
                            document_scale_label=policy_ctx.document_scale_label,
                        )
                        deterministic_md = build_deterministic_fallback_report(bundle, findings)
                        v_errs = ["PLAN_VALIDATION_FAILED", *val_errors]
                        zt.audit_repo.log_qa_audit(
                            qa_id=f"QA-{_uuid.uuid4().hex[:10]}",
                            run_id=run_id,
                            document_id=active_doc_id,
                            question=effective_prompt,
                            planner_json=plan.model_dump(mode="json"),
                            execution_bundle_json=bundle.model_dump(mode="json"),
                            verifier_status="FALLBACK_DETERMINISTIC_ONLY",
                            verifier_errors=v_errs,
                            model_name="deterministic_only",
                        )
                        yield _sse("delta", {"delta": deterministic_md})
                        yield _sse("done", {
                            "document_id": active_doc_id,
                            "result_status": result_status,
                            "verification_status": "FALLBACK_DETERMINISTIC_ONLY",
                            "verifier_errors": v_errs,
                            "answer": deterministic_md,
                            "stored_data": {
                                "verification_status": "FALLBACK_DETERMINISTIC_ONLY",
                                "verifier_errors": v_errs,
                                "query_plan": plan.model_dump(mode="json"),
                                "verified_execution_bundle": bundle.model_dump(mode="json"),
                                "matched_line_items": [],
                            },
                            "stage_a": stage_a_payload,
                        })
                        return

                    bundle = execute_query_plan(plan, doc, summary, db_path=db.db_path, policy_ctx=policy_ctx)
                    deterministic_md = render_markdown_from_bundle(
                        bundle, findings, audit_run=audit_run, currency=doc.currency
                    )
                    yield _sse("delta", {"delta": deterministic_md})

                    stored_payload = {
                        "verification_status": "DETERMINISTIC_ONLY",
                        "query_plan": plan.model_dump(mode="json"),
                        "verified_execution_bundle": bundle.model_dump(mode="json"),
                        "matched_line_items": bundle.evidence_rows,
                    }

                    if not online or bundle.feasibility == "NOT_IN_EVIDENCE":
                        v_stat = "NOT_IN_EVIDENCE" if bundle.feasibility == "NOT_IN_EVIDENCE" else "DETERMINISTIC_ONLY"
                        stored_payload["verification_status"] = v_stat
                        zt.audit_repo.log_qa_audit(
                            qa_id=f"QA-{_uuid.uuid4().hex[:10]}",
                            run_id=run_id,
                            document_id=active_doc_id,
                            question=effective_prompt,
                            planner_json=plan.model_dump(mode="json"),
                            execution_bundle_json=bundle.model_dump(mode="json"),
                            verifier_status=v_stat,
                            verifier_errors=val_errors,
                            model_name="deterministic_only",
                        )
                        yield _sse("done", {
                            "document_id": active_doc_id,
                            "result_status": result_status,
                            "verification_status": v_stat,
                            "answer": deterministic_md,
                            "stored_data": stored_payload,
                            "stage_a": stage_a_payload,
                        })
                        return

                    # Step 5: Optional 2-3 sentence Auditor Note, streamed live and HARD-GATED
                    note_sys = (
                        "You are an audit reviewer. Write ONLY a 2-3 sentence plain-English Auditor Note "
                        "summarizing the verified result. Respect each metric's `semantic_kind` and `unit_kind` "
                        "(NEVER describe a ROW_COUNT or COUNT_DELTA metric as a currency amount or footing discrepancy). "
                        "Use ONLY exact numbers from VERIFIED_METRICS and AUDIT_FINDINGS. Do NOT create tables or compute new numbers."
                    )
                    note_usr = (
                        f"QUESTION: {effective_prompt}\n"
                        f"VERIFIED_METRICS: {json.dumps([m.model_dump() for m in bundle.metrics])}\n"
                        f"AUDIT_STATUS: {result_status}\n"
                    )
                    yield _sse("status", {"message": "Streaming Auditor Note..."})
                    note_header = "\n\n### Auditor Note\n"
                    yield _sse("delta", {"delta": note_header})

                    t0 = _time.perf_counter()
                    note_parts: List[str] = []
                    reason_parts: List[str] = []
                    token_count = 0
                    finish_reason: Optional[str] = None

                    for chunk in llama_client.chat_stream(
                        messages=[{"role": "system", "content": note_sys}, {"role": "user", "content": note_usr}],
                        temperature=0.0,
                        max_tokens=256,
                    ):
                        ctype = chunk.get("type")
                        if ctype == "reasoning":
                            d = chunk.get("delta") or ""
                            if d:
                                token_count += 1
                                reason_parts.append(d)
                                elapsed = max(_time.perf_counter() - t0, 0.001)
                                yield _sse("thinking", {"delta": d, "tokens": token_count, "tok_per_sec": round(token_count / elapsed, 1)})
                        elif ctype == "content":
                            d = chunk.get("delta") or ""
                            if d:
                                token_count += 1
                                note_parts.append(d)
                                elapsed = max(_time.perf_counter() - t0, 0.001)
                                yield _sse("delta", {"delta": d, "tokens": token_count, "tok_per_sec": round(token_count / elapsed, 1)})
                        elif ctype == "done":
                            finish_reason = chunk.get("finish_reason")

                    total_elapsed = max(_time.perf_counter() - t0, 0.001)
                    note_text = "".join(note_parts).strip()
                    gate_errors = verify_generated_prose(
                        note_text, bundle, doc, summary,
                        audit_run=audit_run, findings=findings,
                        finish_reason=finish_reason, question=effective_prompt,
                    )
                    if gate_errors or not note_text:
                        v_stat = "DETERMINISTIC_ONLY"
                        final_answer = deterministic_md
                        yield _sse("replace", {"answer": final_answer})
                    else:
                        v_stat = "VERIFIED_PASS"
                        final_answer = f"{deterministic_md}{note_header}{note_text}"

                    stored_payload["verification_status"] = v_stat
                    stored_payload["verifier_errors"] = gate_errors
                    zt.audit_repo.log_qa_audit(
                        qa_id=f"QA-{_uuid.uuid4().hex[:10]}",
                        run_id=run_id,
                        document_id=active_doc_id,
                        question=prompt,
                        planner_json=plan.model_dump(mode="json"),
                        execution_bundle_json=bundle.model_dump(mode="json"),
                        verifier_status=v_stat,
                        verifier_errors=gate_errors,
                        model_name="Ministral-3-14B-Reasoning-2512-Q4_K_M",
                    )
                    yield _sse("done", {
                        "document_id": active_doc_id,
                        "result_status": result_status,
                        "verification_status": v_stat,
                        "tokens": token_count,
                        "tok_per_sec": round(token_count / total_elapsed, 1),
                        "elapsed_s": round(total_elapsed, 2),
                        "answer": final_answer,
                        "reasoning": "".join(reason_parts) or None,
                        "stored_data": stored_payload,
                        "stage_a": stage_a_payload,
                    })
                    return

                # Standalone non-document chat streams directly from Ministral 3 14B
                if not online:
                    yield _sse("error", {"message": "Ministral 3 14B (llama-server) is offline. Attach a document for deterministic audit or start llama-server on port 8081."})
                    return
                messages = [
                    {"role": "system", "content": _PLAYGROUND_SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ]
                yield _sse("status", {"message": "Streaming Ministral 3 14B..."})

                t0 = _time.perf_counter()
                ans_parts: List[str] = []
                reason_parts: List[str] = []
                token_count = 0

                for chunk in llama_client.chat_stream(
                    messages=messages,
                    temperature=0.2,
                    max_tokens=2048,
                ):
                    ctype = chunk.get("type")
                    if ctype == "reasoning":
                        d = chunk.get("delta") or ""
                        if d:
                            token_count += 1
                            reason_parts.append(d)
                            elapsed = max(_time.perf_counter() - t0, 0.001)
                            yield _sse("thinking", {
                                "delta": d,
                                "tokens": token_count,
                                "tok_per_sec": round(token_count / elapsed, 1),
                            })
                    elif ctype == "content":
                        d = chunk.get("delta") or ""
                        if d:
                            token_count += 1
                            ans_parts.append(d)
                            elapsed = max(_time.perf_counter() - t0, 0.001)
                            yield _sse("delta", {
                                "delta": d,
                                "tokens": token_count,
                                "tok_per_sec": round(token_count / elapsed, 1),
                            })

                total_elapsed = max(_time.perf_counter() - t0, 0.001)
                yield _sse("done", {
                    "document_id": active_doc_id,
                    "result_status": result_status,
                    "tokens": token_count,
                    "tok_per_sec": round(token_count / total_elapsed, 1),
                    "elapsed_s": round(total_elapsed, 2),
                    "answer": "".join(ans_parts),
                    "reasoning": "".join(reason_parts) or None,
                    "stored_data": stored_payload,
                    "stage_a": stage_a_payload,
                })
            except Exception as exc:  # noqa: BLE001
                yield _sse("error", {"message": str(exc)})

        return StreamingResponse(_event_gen(), media_type="text/event-stream")

    return application


app = create_app()
