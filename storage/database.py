"""
SQLite Financial Knowledge Store — Database Connection & Schema Manager.

Implements all 10 required core tables with foreign keys, indexes, versioned
traceability, and dependency-aware stale-result invalidation:
  1. documents
  2. document_versions
  3. transactions
  4. extracted_evidence
  5. financial_summaries
  6. audit_runs
  7. audit_findings
  8. computed_metrics
  9. rule_versions
 10. processing_logs
Plus:
 11. query_and_calculation_logs (for Section 13 & 16 full query/what-if traceability)
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from config import DEFAULT_DB_PATH

SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

-- 1. Documents (logical document identity, points to latest version)
CREATE TABLE IF NOT EXISTS documents (
    document_id             TEXT PRIMARY KEY,
    statement_id            TEXT NOT NULL,
    document_type           TEXT NOT NULL,
    account_reference       TEXT NOT NULL,
    currency                TEXT NOT NULL,
    current_version         INTEGER NOT NULL DEFAULT 1,
    processing_status       TEXT NOT NULL DEFAULT 'INGESTED',
    extraction_status       TEXT NOT NULL DEFAULT 'ACCEPTABLE',
    data_quality_status     TEXT NOT NULL DEFAULT 'COMPLETE',
    created_at_utc          TEXT NOT NULL,
    updated_at_utc          TEXT NOT NULL
);

-- 2. Document Versions (immutable version history + content hash)
CREATE TABLE IF NOT EXISTS document_versions (
    document_id                 TEXT NOT NULL,
    version                     INTEGER NOT NULL,
    content_hash                TEXT NOT NULL,
    source_filename             TEXT,
    extraction_method           TEXT NOT NULL,
    statement_period            TEXT,
    opening_balance             TEXT,
    reported_closing_balance    TEXT,
    reported_total_credits      TEXT,
    reported_total_debits       TEXT,
    reported_transaction_count  INTEGER,
    expected_references_json    TEXT,
    metadata_json               TEXT,
    raw_document_json           TEXT NOT NULL,
    is_current                  INTEGER NOT NULL DEFAULT 1,
    ingested_at_utc             TEXT NOT NULL,
    PRIMARY KEY (document_id, version),
    FOREIGN KEY (document_id) REFERENCES documents(document_id) ON DELETE CASCADE
);

-- 3. Transactions (normalized canonical rows tied to document version)
CREATE TABLE IF NOT EXISTS transactions (
    id                      INTEGER PRIMARY KEY AUTOINCREMENT,
    document_id             TEXT NOT NULL,
    document_version        INTEGER NOT NULL,
    transaction_id          TEXT NOT NULL,
    txn_date                TEXT NOT NULL,
    description             TEXT NOT NULL,
    reference               TEXT,
    debit                   TEXT,
    credit                  TEXT,
    running_balance         TEXT,
    currency                TEXT,
    source_page             INTEGER,
    source_bbox_json        TEXT,
    raw_extracted_text      TEXT,
    extraction_method       TEXT NOT NULL,
    extraction_confidence   REAL,
    raw_fields_json         TEXT,
    FOREIGN KEY (document_id, document_version)
        REFERENCES document_versions(document_id, version) ON DELETE CASCADE
);

-- 4. Extracted Evidence (provenance records)
CREATE TABLE IF NOT EXISTS extracted_evidence (
    evidence_id             TEXT PRIMARY KEY,
    document_id             TEXT NOT NULL,
    document_version        INTEGER NOT NULL,
    transaction_id          TEXT,
    page_number             INTEGER,
    bbox_json               TEXT,
    raw_extracted_text      TEXT,
    raw_value_json          TEXT,
    normalized_value_json   TEXT,
    extraction_method       TEXT,
    extraction_confidence   REAL,
    rule_id                 TEXT,
    rule_version            TEXT,
    calculation_inputs_json TEXT,
    FOREIGN KEY (document_id, document_version)
        REFERENCES document_versions(document_id, version) ON DELETE CASCADE
);

-- 5. Audit Runs (each processing/audit execution gets a unique run ID)
CREATE TABLE IF NOT EXISTS audit_runs (
    audit_run_id            TEXT PRIMARY KEY,
    document_id             TEXT NOT NULL,
    document_version        INTEGER NOT NULL,
    profile_name            TEXT NOT NULL,
    engine_version          TEXT NOT NULL,
    extraction_status       TEXT NOT NULL,
    data_quality_status     TEXT NOT NULL,
    overall_audit_status    TEXT NOT NULL,
    status_counts_json      TEXT NOT NULL,
    confirmed_failures_json TEXT NOT NULL,
    review_items_json       TEXT NOT NULL,
    validation_issues_json  TEXT NOT NULL,
    is_current              INTEGER NOT NULL DEFAULT 1,
    invalidated_at_utc      TEXT,
    invalidation_reason     TEXT,
    created_at_utc          TEXT NOT NULL,
    FOREIGN KEY (document_id, document_version)
        REFERENCES document_versions(document_id, version) ON DELETE CASCADE
);

-- 6. Financial Summaries (precomputed summary per audit run)
CREATE TABLE IF NOT EXISTS financial_summaries (
    summary_id                      INTEGER PRIMARY KEY AUTOINCREMENT,
    audit_run_id                    TEXT NOT NULL,
    document_id                     TEXT NOT NULL,
    document_version                INTEGER NOT NULL,
    currency                        TEXT NOT NULL,
    opening_balance                 TEXT,
    reported_closing_balance        TEXT,
    calculated_closing_balance      TEXT,
    closing_balance_variance        TEXT,
    total_credits                   TEXT NOT NULL,
    total_debits                    TEXT NOT NULL,
    net_movement                    TEXT NOT NULL,
    gross_volume                    TEXT NOT NULL,
    transaction_count               INTEGER NOT NULL,
    credit_transaction_count        INTEGER NOT NULL,
    debit_transaction_count         INTEGER NOT NULL,
    zero_value_transaction_count    INTEGER NOT NULL DEFAULT 0,
    missing_amount_transaction_count INTEGER NOT NULL DEFAULT 0,
    is_current                      INTEGER NOT NULL DEFAULT 1,
    FOREIGN KEY (audit_run_id) REFERENCES audit_runs(audit_run_id) ON DELETE CASCADE
);

-- 7. Audit Findings (one row per executed deterministic rule)
CREATE TABLE IF NOT EXISTS audit_findings (
    finding_id              TEXT PRIMARY KEY,
    audit_run_id            TEXT NOT NULL,
    document_id             TEXT NOT NULL,
    document_version        INTEGER NOT NULL,
    rule_id                 TEXT NOT NULL,
    rule_name               TEXT NOT NULL,
    rule_version            TEXT NOT NULL,
    category                TEXT NOT NULL,
    severity                TEXT NOT NULL,
    status                  TEXT NOT NULL,
    reason_code             TEXT NOT NULL,
    summary                 TEXT NOT NULL,
    expected_value_json     TEXT,
    actual_value_json       TEXT,
    variance_json           TEXT,
    calculation_inputs_json TEXT,
    calculated_values_json  TEXT,
    evidence_refs_json      TEXT,
    limitations_json        TEXT,
    execution_time_ms       REAL NOT NULL DEFAULT 0.0,
    is_current              INTEGER NOT NULL DEFAULT 1,
    FOREIGN KEY (audit_run_id) REFERENCES audit_runs(audit_run_id) ON DELETE CASCADE
);

-- 8. Computed Metrics (precomputed analytics: daily/monthly/high-low/channel)
CREATE TABLE IF NOT EXISTS computed_metrics (
    metric_id               INTEGER PRIMARY KEY AUTOINCREMENT,
    audit_run_id            TEXT NOT NULL,
    document_id             TEXT NOT NULL,
    document_version        INTEGER NOT NULL,
    metric_key              TEXT NOT NULL,
    metric_value_json       TEXT NOT NULL,
    is_current              INTEGER NOT NULL DEFAULT 1,
    FOREIGN KEY (audit_run_id) REFERENCES audit_runs(audit_run_id) ON DELETE CASCADE
);

-- 9. Rule Versions (catalog of deterministic rules and versions executed)
CREATE TABLE IF NOT EXISTS rule_versions (
    rule_id                 TEXT NOT NULL,
    version                 TEXT NOT NULL,
    rule_name               TEXT NOT NULL,
    category                TEXT NOT NULL,
    severity                TEXT NOT NULL,
    execution_mode          TEXT NOT NULL,
    description             TEXT,
    registered_at_utc       TEXT NOT NULL,
    PRIMARY KEY (rule_id, version)
);

-- 10. Processing Logs (audit trail of ingestion, processing, invalidation)
CREATE TABLE IF NOT EXISTS processing_logs (
    log_id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    document_id             TEXT,
    document_version        INTEGER,
    audit_run_id            TEXT,
    event_type              TEXT NOT NULL,
    status                  TEXT NOT NULL,
    message                 TEXT NOT NULL,
    details_json            TEXT,
    created_at_utc          TEXT NOT NULL
);

-- 11. Query & On-Demand Calculation Logs (Section 13 & 16 traceability)
CREATE TABLE IF NOT EXISTS query_and_calculation_logs (
    request_id              TEXT PRIMARY KEY,
    document_ids_json       TEXT NOT NULL,
    query_category          TEXT NOT NULL,
    user_question           TEXT NOT NULL,
    is_hypothetical         INTEGER NOT NULL DEFAULT 0,
    formula                 TEXT,
    inputs_json             TEXT,
    outputs_json            TEXT,
    evidence_refs_json      TEXT,
    answer_status           TEXT,
    created_at_utc          TEXT NOT NULL
);

-- 12. Zero-Trust Q&A Audit Trail (Phase 4)
CREATE TABLE IF NOT EXISTS qa_audit_logs (
    qa_id                   TEXT PRIMARY KEY,
    run_id                  TEXT,
    document_id             TEXT,
    question                TEXT NOT NULL,
    planner_json            TEXT,
    execution_bundle_json   TEXT,
    verifier_status         TEXT NOT NULL,
    verifier_errors_json    TEXT,
    model_name              TEXT,
    created_at_utc          TEXT NOT NULL
);

-- Indexes for fast retrieval
CREATE INDEX IF NOT EXISTS idx_txns_doc_ver ON transactions(document_id, document_version);
CREATE INDEX IF NOT EXISTS idx_txns_date ON transactions(document_id, document_version, txn_date);
CREATE INDEX IF NOT EXISTS idx_txns_ref ON transactions(document_id, document_version, reference);
CREATE INDEX IF NOT EXISTS idx_runs_doc_current ON audit_runs(document_id, is_current);
CREATE INDEX IF NOT EXISTS idx_findings_run ON audit_findings(audit_run_id);
CREATE INDEX IF NOT EXISTS idx_findings_doc_current ON audit_findings(document_id, is_current, rule_id);
CREATE INDEX IF NOT EXISTS idx_summaries_doc_current ON financial_summaries(document_id, is_current);
CREATE INDEX IF NOT EXISTS idx_metrics_doc_current ON computed_metrics(document_id, is_current, metric_key);
CREATE INDEX IF NOT EXISTS idx_logs_doc ON processing_logs(document_id, created_at_utc);
"""


class DatabaseManager:
    """Manages SQLite connections and initializes the 10-table knowledge store."""

    def __init__(self, db_path: Path | str = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def initialize(self) -> None:
        with self.connect() as conn:
            conn.executescript(SCHEMA_SQL)
            self._apply_migrations(conn)

    @staticmethod
    def _apply_migrations(conn: sqlite3.Connection) -> None:
        """Idempotent additive ALTER TABLE migrations for existing Knowledge Store DBs."""
        migrations = {
            "documents": [
                ("document_profile", "TEXT DEFAULT 'BANK_STATEMENT'"),
                ("doc_sha256", "TEXT"),
                ("extractor_version", "TEXT DEFAULT '1.0.0'"),
                ("rule_engine_version", "TEXT DEFAULT '1.0.0'"),
            ],
            "document_versions": [
                ("reported_net_movement", "TEXT"),
            ],
            "transactions": [
                ("row_uid", "TEXT"),
                ("sl_no", "TEXT"),
                ("section", "TEXT DEFAULT 'OTHER'"),
                ("account_code", "TEXT"),
                ("account_code_prefix", "TEXT"),
                ("amount", "TEXT"),
                ("quantity", "TEXT"),
                ("unit_rate", "TEXT"),
                ("raw_amount_text", "TEXT"),
                ("is_blank_amount", "INTEGER NOT NULL DEFAULT 0"),
                ("is_subtotal_row", "INTEGER NOT NULL DEFAULT 0"),
                ("normalization_warnings_json", "TEXT"),
                ("debit_minor", "INTEGER"),
                ("credit_minor", "INTEGER"),
                ("amount_minor", "INTEGER"),
                ("running_balance_minor", "INTEGER"),
                ("txn_epoch_day", "INTEGER"),
            ],
            "financial_summaries": [
                ("calculated_net_movement", "TEXT"),
                ("reported_net_movement_implied", "TEXT"),
                ("net_movement_distortion", "TEXT"),
                ("non_contra_income", "TEXT"),
                ("non_contra_expenditure", "TEXT"),
            ],
        }
        for table, cols in migrations.items():
            existing = {row["name"] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()}
            for col_name, col_def in cols:
                if col_name not in existing:
                    conn.execute(f"ALTER TABLE {table} ADD COLUMN {col_name} {col_def};")

        # Backfill minor-unit integer columns & epoch days for legacy rows when needed
        rows_need_backfill = conn.execute(
            """
            SELECT id, txn_date, debit, credit, amount, running_balance, currency
            FROM transactions
            WHERE amount_minor IS NULL AND (amount IS NOT NULL OR debit IS NOT NULL OR credit IS NOT NULL)
            """
        ).fetchall()
        if rows_need_backfill:
            from datetime import date as _dt_date, datetime as _dt_datetime
            from decimal import Decimal as _Dec, InvalidOperation as _InvOp, ROUND_HALF_UP as _RHU

            def _minor(raw_s, curr):
                if raw_s is None or str(raw_s).strip() == "":
                    return None
                try:
                    d = _Dec(str(raw_s))
                except _InvOp:
                    return None
                sc = 0 if (curr or "").upper() == "JPY" else 2
                return int((d * (_Dec(10) ** sc)).quantize(_Dec("1"), rounding=_RHU))

            def _epoch(ds):
                try:
                    return (_dt_datetime.strptime(str(ds or "").strip(), "%Y-%m-%d").date() - _dt_date(1970, 1, 1)).days
                except ValueError:
                    return None

            for r in rows_need_backfill:
                curr = r["currency"] or ""
                conn.execute(
                    """
                    UPDATE transactions
                    SET debit_minor = ?, credit_minor = ?, amount_minor = ?, running_balance_minor = ?, txn_epoch_day = ?
                    WHERE id = ?
                    """,
                    (
                        _minor(r["debit"], curr),
                        _minor(r["credit"], curr),
                        _minor(r["amount"], curr),
                        _minor(r["running_balance"], curr),
                        _epoch(r["txn_date"]),
                        r["id"],
                    ),
                )
