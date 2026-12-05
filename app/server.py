"""
FastAPI Backend + Managed llama-server Runtime for BFSI Audit Studio.

Exposes:
  - Interactive Web UI at `/`
  - Pipeline endpoints for sample ingestion, file upload, Stage-A re-audit,
    Stage-B evidence-grounded Q&A, cross-document comparison, and JSON report export
  - Direct Ministral-3 8B AuditV4 multimodal inference + llama-server start/stop controls
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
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
            return pipeline.query_document(
                document_id=req.document_id,
                question=req.question,
                comparison_document_id=req.compare_with or None,
                use_llm=req.use_llm,
                temperature=req.temperature,
                max_tokens=req.max_tokens,
            )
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
            def _llm_call(sys_p: str, usr_p: str, schema: Optional[Dict[str, Any]]) -> str:
                res = llama_client.chat(
                    messages=[{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}],
                    temperature=0.0,
                    max_tokens=req.max_tokens,
                    response_format=schema,
                )
                return res.content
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
    ) -> Dict[str, Any]:
        saved_path: Optional[Path] = None
        if file is not None and file.filename:
            safe_name = Path(file.filename).name
            UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
            saved_path = UPLOADS_DIR / safe_name
            saved_path.write_bytes(await file.read())
        try:
            return pipeline.chat_turn(
                prompt=prompt,
                document_id=document_id,
                file_path=saved_path,
                comparison_document_id=compare_with or None,
                profile_name=profile,
                use_llm=use_llm,
            )
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    return application


app = create_app()
