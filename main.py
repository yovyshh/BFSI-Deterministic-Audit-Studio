#!/usr/bin/env python3
"""
BFSI Compute-First Financial Intelligence & Audit Engine — CLI.

Commands:
  python main.py ingest  --input samples/valid_statement.json [--document-id STMT001]
  python main.py process --document-id STMT001 [--profile BANK_STATEMENT_INTEGRITY]
  python main.py summary --document-id STMT001
  python main.py audit   --document-id STMT001
  python main.py query   --document-id STMT001 --question "What is the total deposit?"
  python main.py compare --left STMT001 --right STMT002
  python main.py report  --document-id STMT001 [--output reports/STMT001.json]
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Optional

from audit.rule_executor import PrecomputationPipeline
from config import DEFAULT_DB_PATH
from ingestion.document_ingestion import DocumentIngestionService
from integrations.auditv4_adapter import answer_question
from reporting.audit_report import AuditReportBuilder
from reporting.response_formatter import ResponseFormatter
from storage.audit_repository import AuditRepository
from storage.database import DatabaseManager
from storage.financial_repository import FinancialRepository


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="BFSI Compute-First Financial Intelligence & Audit Engine CLI")
    p.add_argument("--db", default=str(DEFAULT_DB_PATH), help="Path to SQLite knowledge store database.")
    p.add_argument("--verbose", action="store_true", help="Enable verbose logging.")
    sub = p.add_subparsers(dest="command", required=True)

    # ingest
    p_ing = sub.add_parser("ingest", help="Ingest a JSON, CSV, PDF, or Image financial document.")
    p_ing.add_argument("--input", required=True, help="Path to input document file.")
    p_ing.add_argument("--document-id", default=None, help="Optional explicit document_id.")
    p_ing.add_argument("--auto-process", action="store_true", help="Also run Stage-A precomputation immediately.")

    # process
    p_proc = sub.add_parser("process", help="Run Stage-A precomputation and deterministic audit profile.")
    p_proc.add_argument("--document-id", required=True, help="Stored document_id to process.")
    p_proc.add_argument("--profile", default="BANK_STATEMENT_INTEGRITY", help="Audit profile name.")
    p_proc.add_argument("--compare-with", default=None, help="Optional comparison document_id.")

    # summary
    p_sum = sub.add_parser("summary", help="Display precomputed financial summary for a processed document.")
    p_sum.add_argument("--document-id", required=True, help="Stored document_id.")

    # audit
    p_aud = sub.add_parser("audit", help="Display current deterministic audit findings for a document.")
    p_aud.add_argument("--document-id", required=True, help="Stored document_id.")

    # query
    p_qry = sub.add_parser("query", help="Ask a grounded financial question (Stage B).")
    p_qry.add_argument("--document-id", required=True, help="Stored document_id.")
    p_qry.add_argument("--question", required=True, help="User financial question.")
    p_qry.add_argument("--compare-with", default=None, help="Optional secondary document_id for comparison queries.")
    p_qry.add_argument("--json", action="store_true", dest="as_json", help="Print raw GroundedAnswer JSON.")

    # compare
    p_cmp = sub.add_parser("compare", help="Compare two stored documents deterministically.")
    p_cmp.add_argument("--left", required=True, help="Left (primary) document_id.")
    p_cmp.add_argument("--right", required=True, help="Right (comparison) document_id.")

    # report
    p_rep = sub.add_parser("report", help="Export full JSON audit report to reports/.")
    p_rep.add_argument("--document-id", required=True, help="Stored document_id.")
    p_rep.add_argument("--output", default=None, help="Optional custom JSON output path.")

    return p


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    db = DatabaseManager(Path(args.db))

    if args.command == "ingest":
        svc = DocumentIngestionService(db)
        doc = svc.process_file(Path(args.input), document_id=args.document_id)
        print(
            f"Ingested document '{doc.document_id}' (version={doc.version}, "
            f"txns={len(doc.transactions)}, extraction={doc.extraction_status.value}, "
            f"quality={doc.data_quality_status.value})."
        )
        if args.auto_process:
            pipe = PrecomputationPipeline(db)
            run_sum, _, _, findings = pipe.process_document(doc.document_id)
            print(ResponseFormatter.format_audit(run_sum.model_dump(mode="json"), [f.model_dump(mode="json") for f in findings]))
        return 0

    if args.command == "process":
        pipe = PrecomputationPipeline(db)
        run_sum, _, _, findings = pipe.process_document(
            document_id=args.document_id,
            profile_name=args.profile,
            comparison_document_id=args.compare_with,
        )
        print(ResponseFormatter.format_audit(run_sum.model_dump(mode="json"), [f.model_dump(mode="json") for f in findings]))
        return 0

    if args.command == "summary":
        fin_repo = FinancialRepository(db)
        summary = fin_repo.get_current_summary(args.document_id)
        if not summary:
            print(f"No current precomputed summary for '{args.document_id}'. Run 'process' first.")
            return 1
        metrics = fin_repo.get_current_metrics(args.document_id)
        print(ResponseFormatter.format_summary(summary, metrics))
        return 0

    if args.command == "audit":
        audit_repo = AuditRepository(db)
        run = audit_repo.get_current_audit_run(args.document_id)
        if not run:
            print(f"No current audit run for '{args.document_id}'. Run 'process' first.")
            return 1
        findings = audit_repo.get_current_findings(args.document_id)
        print(ResponseFormatter.format_audit(run, findings))
        return 0

    if args.command == "query":
        ans = answer_question(
            document_id=args.document_id,
            user_question=args.question,
            db=db,
            comparison_document_id=args.compare_with,
        )
        if args.as_json:
            print(json.dumps(ans.model_dump(mode="json"), indent=2, ensure_ascii=False))
        else:
            print(ResponseFormatter.format_answer(ans))
        return 0

    if args.command == "compare":
        ans = answer_question(
            document_id=args.left,
            user_question=f"Compare {args.left} with {args.right}",
            db=db,
            comparison_document_id=args.right,
        )
        print(ResponseFormatter.format_answer(ans))
        return 0

    if args.command == "report":
        builder = AuditReportBuilder(db)
        out = builder.export_json(
            document_id=args.document_id,
            output_path=Path(args.output) if args.output else None,
        )
        print(f"Full audit report exported to: {out}")
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
