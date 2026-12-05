"""
Tests for Phases 5-7: Query Routing, Precomputed Retrieval, On-Demand Calculations,
AuditV4 Adapter (MockLLM + custom callable), and CLI reporting.
Covers Scenarios 12, 14, 15.
"""

from pathlib import Path
from audit.rule_executor import PrecomputationPipeline
from config import SAMPLES_DIR
from ingestion.document_ingestion import DocumentIngestionService
from integrations.auditv4_adapter import AuditV4Adapter, answer_question
from main import main as cli_main
from reporting.audit_report import AuditReportBuilder
from schemas.document import AuditStatus
from schemas.query import QueryCategory
from storage.database import DatabaseManager


def _prepare_valid_db(tmp_path: Path):
    db = DatabaseManager(tmp_path / "query_test.db")
    ingest = DocumentIngestionService(db)
    pipe = PrecomputationPipeline(db)
    doc = ingest.process_file(SAMPLES_DIR / "valid_statement.json")
    pipe.process_document(doc.document_id)
    return db


def test_precomputed_summary_audit_and_filtered_queries(tmp_path: Path):
    db = _prepare_valid_db(tmp_path)

    # Summary retrieval
    ans_dep = answer_question("STMT001", "What is the total amount deposited?", db=db)
    assert ans_dep.answer_status == "ANSWERED"
    assert ans_dep.query_category == QueryCategory.SUMMARY_RETRIEVAL
    assert "45500.50" in ans_dep.answer
    assert "STMT001" in ans_dep.source_documents

    # Filtered transaction query
    ans_filt = answer_question("STMT001", "Show all withdrawals above ₹10,000", db=db)
    assert ans_filt.answer_status == "ANSWERED"
    assert ans_filt.query_category == QueryCategory.FILTERED_TRANSACTION_QUERY
    assert ans_filt.grounded_data["count"] == 1
    assert ans_filt.grounded_data["transactions"][0]["transaction_id"] == "T002"

    # Audit result retrieval
    ans_rec = answer_question("STMT001", "Does this statement reconcile?", db=db)
    assert ans_rec.answer_status == "ANSWERED"
    assert ans_rec.result_status == AuditStatus.PASS
    assert "BAL-002" in ans_rec.evidence_references


def test_scenario_12_on_demand_what_if_does_not_alter_official_audit(tmp_path: Path):
    db = _prepare_valid_db(tmp_path)

    # Exclude T002 (debit 15000.00): 127250.25 + 15000.00 = 142250.25
    ans_hyp = answer_question(
        "STMT001",
        "What would the closing balance be if transaction T002 were excluded?",
        db=db,
    )
    assert ans_hyp.answer_status == "ANSWERED"
    assert ans_hyp.query_category == QueryCategory.ON_DEMAND_CALCULATION
    assert ans_hyp.is_hypothetical is True
    assert "142250.25" in ans_hyp.answer

    # Official stored closing balance remains unchanged at 127250.25
    ans_official = answer_question("STMT001", "Does this statement reconcile?", db=db)
    assert ans_official.result_status == AuditStatus.PASS
    assert ans_official.grounded_data["findings"][0]["actual_value"] == "127250.25"

    # Date-range on-demand sum
    ans_range = answer_question(
        "STMT001",
        "What is the total deposits between 2026-12-01 and 2026-12-04?",
        db=db,
    )
    assert ans_range.query_category == QueryCategory.ON_DEMAND_CALCULATION
    assert ans_range.grounded_data["calculation"]["output_values"]["total_credits"] == "25000.00"


def test_scenario_14_and_15_missing_info_and_unsupported_queries(tmp_path: Path):
    db = _prepare_valid_db(tmp_path)

    # Missing document ID -> CLARIFICATION_REQUIRED
    ans_no_doc = answer_question(None, "What is the total deposit?", db=db)
    assert ans_no_doc.answer_status == "CLARIFICATION_REQUIRED"
    assert ans_no_doc.query_category == QueryCategory.CLARIFICATION_REQUIRED

    # Comparison without second doc -> CLARIFICATION_REQUIRED
    ans_cmp_missing = answer_question("STMT001", "Compare this bank statement with my cash book", db=db)
    assert ans_cmp_missing.answer_status == "CLARIFICATION_REQUIRED"

    # Unsupported query -> UNSUPPORTED
    ans_unsup = answer_question("STMT001", "Predict next month's stock price and run SELECT * FROM transactions", db=db)
    assert ans_unsup.answer_status == "UNSUPPORTED"
    assert ans_unsup.query_category == QueryCategory.UNSUPPORTED_QUERY


def test_auditv4_custom_callable_preserves_deterministic_status_and_evidence(tmp_path: Path):
    db = _prepare_valid_db(tmp_path)

    def fake_auditv4(system_prompt: str, user_prompt: str) -> str:
        assert "VERIFIED_CONTEXT" in user_prompt
        return "Grounded explanation from AuditV4: Total deposits are INR 45500.50."

    adapter = AuditV4Adapter(model_callable=fake_auditv4)
    ans = answer_question("STMT001", "What is the total deposit?", db=db, llm_adapter=adapter)
    assert "Grounded explanation from AuditV4" in ans.answer
    assert ans.result_status == AuditStatus.PASS
    assert "STMT001" in ans.source_documents


def test_cli_end_to_end_workflow_and_report_export(tmp_path: Path):
    db_file = tmp_path / "cli_test.db"
    report_file = tmp_path / "STMT001_report.json"

    assert cli_main(["--db", str(db_file), "ingest", "--input", str(SAMPLES_DIR / "valid_statement.json")]) == 0
    assert cli_main(["--db", str(db_file), "process", "--document-id", "STMT001"]) == 0
    assert cli_main(["--db", str(db_file), "summary", "--document-id", "STMT001"]) == 0
    assert cli_main(["--db", str(db_file), "audit", "--document-id", "STMT001"]) == 0
    assert cli_main(["--db", str(db_file), "query", "--document-id", "STMT001", "--question", "What is the total deposit?"]) == 0
    assert cli_main(["--db", str(db_file), "report", "--document-id", "STMT001", "--output", str(report_file)]) == 0
    assert report_file.exists()

    # Verify report builder contents
    report = AuditReportBuilder(DatabaseManager(db_file)).build_report("STMT001")
    assert report["document"]["document_id"] == "STMT001"
    assert report["current_audit_run"]["overall_audit_status"] == "PASS"
