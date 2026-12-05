"""
Tests for Phases 2-4: Ingestion (JSON, CSV, PyMuPDF PDF), Computation Engines,
and Audit Rule Profiles.
Covers Scenarios 1, 2, 3, 4, 5, 8, 10, 11.
"""

from pathlib import Path
from audit.rule_executor import PrecomputationPipeline
from config import SAMPLES_DIR
from ingestion.document_ingestion import DocumentIngestionService
from schemas.document import AuditStatus, ExtractionStatus
from storage.database import DatabaseManager


def _setup(tmp_path: Path):
    db = DatabaseManager(tmp_path / "test_knowledge.db")
    ingest = DocumentIngestionService(db)
    pipe = PrecomputationPipeline(db)
    return db, ingest, pipe


def test_scenario_1_fully_reconciled_statement(tmp_path: Path):
    _, ingest, pipe = _setup(tmp_path)
    doc = ingest.process_file(SAMPLES_DIR / "valid_statement.json")
    run_sum, summary, analytics, findings = pipe.process_document(doc.document_id)

    assert run_sum.overall_audit_status == AuditStatus.PASS
    assert str(summary.calculated_closing_balance) == "127250.25"
    assert str(summary.closing_balance_variance) == "0.00"
    assert analytics.highest_credit["transaction_id"] == "T001"
    assert analytics.highest_debit["transaction_id"] == "T002"
    assert all(f.status == AuditStatus.PASS for f in findings)


def test_scenario_2_closing_balance_mismatch(tmp_path: Path):
    _, ingest, pipe = _setup(tmp_path)
    doc = ingest.process_file(SAMPLES_DIR / "discrepant_statement.json")
    run_sum, summary, _, findings = pipe.process_document(doc.document_id)

    assert run_sum.overall_audit_status == AuditStatus.FAIL
    by_rule = {f.rule_id: f for f in findings}
    assert by_rule["BAL-002"].status == AuditStatus.FAIL
    assert by_rule["BAL-002"].variance == "-850.00"
    assert str(summary.closing_balance_variance) == "-850.00"


def test_scenario_3_incorrect_running_balance(tmp_path: Path):
    _, ingest, pipe = _setup(tmp_path)
    doc = ingest.process_file(SAMPLES_DIR / "running_balance_error.json")
    run_sum, _, _, findings = pipe.process_document(doc.document_id)

    assert run_sum.overall_audit_status == AuditStatus.FAIL
    by_rule = {f.rule_id: f for f in findings}
    assert by_rule["BAL-003"].status == AuditStatus.FAIL
    assert by_rule["BAL-003"].calculated_values["mismatch_count"] == 1
    assert by_rule["BAL-003"].calculated_values["mismatches"][0]["transaction_id"] == "T202"


def test_scenario_4_duplicate_transaction_candidates(tmp_path: Path):
    _, ingest, pipe = _setup(tmp_path)
    doc = ingest.process_file(SAMPLES_DIR / "duplicate_statement.json")
    run_sum, _, _, findings = pipe.process_document(doc.document_id)

    assert run_sum.overall_audit_status == AuditStatus.FAIL
    by_rule = {f.rule_id: f for f in findings}
    assert by_rule["DUP-001"].status == AuditStatus.FAIL
    assert by_rule["DUP-001"].calculated_values["exact_duplicate_groups"] == 1
    assert by_rule["DUP-001"].calculated_values["potential_duplicate_groups"] == 1


def test_scenario_8_mathematically_balanced_but_uncertain_ocr_stays_review(tmp_path: Path):
    """Mathematically balanced + AMBIGUOUS OCR must NEVER be marked PASS."""
    _, ingest, pipe = _setup(tmp_path)
    doc = ingest.process_file(SAMPLES_DIR / "ambiguous_ocr_statement.json")
    run_sum, summary, _, findings = pipe.process_document(doc.document_id)

    assert run_sum.extraction_status == ExtractionStatus.AMBIGUOUS
    assert run_sum.overall_audit_status == AuditStatus.REVIEW
    assert str(summary.closing_balance_variance) == "0.00"
    by_rule = {f.rule_id: f for f in findings}
    assert by_rule["BAL-002"].status == AuditStatus.REVIEW
    assert by_rule["BAL-002"].reason_code == "BALANCED_BUT_INPUT_UNCERTAIN"


def test_scenarios_5_10_11_matching_conflicting_and_missing_statements(tmp_path: Path):
    _, ingest, pipe = _setup(tmp_path)
    bank = ingest.process_file(SAMPLES_DIR / "statement_a.json")
    cb_match = ingest.process_file(SAMPLES_DIR / "statement_b_matching.json")
    cb_conflict = ingest.process_file(SAMPLES_DIR / "statement_b_conflicting.json")

    # Scenario 10: Two matching statements
    run_match, _, _, f_match = pipe.process_document(
        bank.document_id,
        profile_name="BANK_RECONCILIATION",
        comparison_document_id=cb_match.document_id,
    )
    assert run_match.overall_audit_status == AuditStatus.PASS
    assert {f.rule_id: f for f in f_match}["CMP-001"].status == AuditStatus.PASS

    # Scenarios 5 & 11: Conflicting + missing from bank
    run_conf, _, _, f_conf = pipe.process_document(
        bank.document_id,
        profile_name="BANK_RECONCILIATION",
        comparison_document_id=cb_conflict.document_id,
    )
    assert run_conf.overall_audit_status == AuditStatus.FAIL
    by_rule = {f.rule_id: f for f in f_conf}
    assert by_rule["CMP-001"].status == AuditStatus.FAIL
    assert by_rule["CMP-001"].calculated_values["conflicting_count"] == 1
    assert by_rule["MIS-001"].status == AuditStatus.FAIL
    assert by_rule["MIS-001"].calculated_values["missing_from_comparison"][0]["missing_reference"] == "REF-CMP-999"


def test_csv_and_pymupdf_digital_pdf_ingestion(tmp_path: Path):
    _, ingest, pipe = _setup(tmp_path)

    # CSV ingestion
    csv_doc = ingest.process_file(SAMPLES_DIR / "transactions_export.csv", document_id="CSV_DOC_1")
    run_csv, summary_csv, _, _ = pipe.process_document(csv_doc.document_id)
    assert str(summary_csv.calculated_closing_balance) == "55000.00"
    assert str(summary_csv.closing_balance_variance) == "0.00"

    # Generate a real digital PDF via PyMuPDF and verify extraction end-to-end
    import pymupdf

    pdf_path = tmp_path / "digital_stmt.pdf"
    pdf = pymupdf.open()
    page = pdf.new_page()
    lines = [
        "Account Number: XXXX8899",
        "Currency: INR",
        "Opening Balance: INR 20,000.00",
        "2026-12-01 | UPI001 | CLIENT RECEIPT | 0.00 | 5,000.00 | 25,000.00",
        "2026-12-02 | NEFT002 | RENT PAYMENT | 2,000.00 | 0.00 | 23,000.00",
        "Reported Closing Balance: INR 23,000.00",
    ]
    y = 72
    for ln in lines:
        page.insert_text((50, y), ln, fontsize=10)
        y += 20
    pdf.save(str(pdf_path))
    pdf.close()

    pdf_doc = ingest.process_file(pdf_path, document_id="PDF_DOC_1")
    assert len(pdf_doc.transactions) == 2
    _, summary_pdf, _, findings_pdf = pipe.process_document(pdf_doc.document_id)
    assert str(summary_pdf.calculated_closing_balance) == "23000.00"
    assert {f.rule_id: f for f in findings_pdf}["BAL-002"].status == AuditStatus.PASS
