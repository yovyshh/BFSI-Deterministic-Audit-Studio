"""
Tests for Phase 4 & Section 16: SQLite Knowledge Store persistence,
audit run history preservation, and dependency-aware stale-result invalidation.
Covers Scenario 13.
"""

import json
from pathlib import Path

from audit.rule_executor import PrecomputationPipeline
from config import SAMPLES_DIR
from ingestion.document_ingestion import DocumentIngestionService
from integrations.auditv4_adapter import answer_question
from schemas.document import AuditStatus, ProcessingStatus
from storage.audit_repository import AuditRepository
from storage.database import DatabaseManager
from storage.document_repository import DocumentRepository
from storage.financial_repository import FinancialRepository


def test_scenario_13_document_update_invalidates_stale_results_and_preserves_history(tmp_path: Path):
    db = DatabaseManager(tmp_path / "invalidation_test.db")
    ingest = DocumentIngestionService(db)
    pipe = PrecomputationPipeline(db)
    doc_repo = DocumentRepository(db)
    fin_repo = FinancialRepository(db)
    audit_repo = AuditRepository(db)

    # 1. Ingest & process v1 (discrepant statement)
    with (SAMPLES_DIR / "discrepant_statement.json").open("r", encoding="utf-8") as fh:
        raw_v1 = json.load(fh)
    doc_v1 = ingest.ingest_dict(raw_v1, document_id="DOC_INV_1")
    run_v1, _, _, _ = pipe.process_document("DOC_INV_1")
    assert doc_v1.version == 1
    assert run_v1.overall_audit_status == AuditStatus.FAIL

    # 2. Replace/correct document to v2 (fix closing balance to 221276.25)
    raw_v2 = dict(raw_v1)
    raw_v2["reported_closing_balance"] = "221276.25"
    doc_v2 = ingest.ingest_dict(raw_v2, document_id="DOC_INV_1", invalidation_reason="Corrected closing balance")
    assert doc_v2.version == 2

    # 3. Verify stale v1 results are invalidated and NOT served as current!
    stored = doc_repo.get_document("DOC_INV_1")
    assert stored.processing_status == ProcessingStatus.INVALIDATED
    assert fin_repo.get_current_summary("DOC_INV_1") is None
    assert audit_repo.get_current_audit_run("DOC_INV_1") is None

    # Querying before reprocessing must NOT return stale v1 numbers
    stale_q = answer_question("DOC_INV_1", "Does this statement reconcile?", db=db)
    assert stale_q.answer_status == "UNAVAILABLE"

    # 4. Reprocess v2 -> now PASS, and v1 run remains preserved in history!
    run_v2, summary_v2, _, _ = pipe.process_document("DOC_INV_1")
    assert run_v2.overall_audit_status == AuditStatus.PASS
    assert str(summary_v2.closing_balance_variance) == "0.00"

    all_runs = audit_repo.get_all_audit_runs("DOC_INV_1")
    assert len(all_runs) == 2
    assert all_runs[0]["is_current"] is False
    assert all_runs[0]["invalidation_reason"] == "Corrected closing balance"
    assert all_runs[1]["is_current"] is True
