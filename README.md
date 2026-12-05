# BFSI Deterministic Audit Studio

A **zero-trust, fail-closed, compute-first** financial intelligence and auditing engine built with Python 3.12 (`decimal.Decimal`), SQLite, FastAPI, Docling, and **Ministral-3-14B-Reasoning-2512**.

> **Core Architecture Principle:** The LLM is **never** trusted to perform arithmetic, copy multi-digit numbers into tables, infer missing accounting facts, or pass an audit on its own. Python `Decimal` owns normalization, validation, audit rules, query execution, equation verification, and deterministic fallback rendering.

## End-to-End Pipeline Architecture

![BFSI Deterministic Audit Studio — Zero-Trust Pipeline Architecture](docs/pipeline_architecture.png)

---

## Key Capabilities

1. **Multi-Document Ingestion & OCR Quarantine**
   - Supports JSON, CSV, digital PDFs (`PyMuPDF`), and scanned PDFs / financial statement images via **Docling** (`RapidOCR` + `TableFormer`) and **Ministral-3-14B Vision** (`llama-server`).
   - Automatic document classification (`BANK_STATEMENT`, `INCOME_EXPENDITURE`, `RECEIPTS_PAYMENTS`, `TRIAL_BALANCE`, `INVOICE_OR_LEDGER`) with manual profile override.
   - Ambiguous or low-confidence extractions are quarantined (`NEEDS_HUMAN_REVIEW`) rather than silently passed.

2. **Deterministic `Decimal` Audit Engine & Account-Code Normalization**
   - Strictly rejects binary `float` for monetary values.
   - Normalizes OCR artifacts (Indian/US comma grouping, space-separated decimals such as `90,000 00`, blank cells vs. explicit `0.00`) and extracts treasury/ledger head codes across `/` and `-` delimiters (`account_code` and `account_code_prefix`).
   - Runs versioned audit rules (`BAL-001`, `BAL-002`, `RUN-001`, `SUB-001`, `CON-001`, `DUP-001`, `QUAL-001`) with explicit `PASS`, `FAIL`, `REVIEW`, `NOT_RUN`, and `NOT_APPLICABLE` statuses.

3. **4-Stage Zero-Trust Q&A Pipeline (`ZeroTrustQAPipeline`)**
   - **Stage 1 (Plan):** LLM emits a `json_schema`-constrained query plan over `DOCUMENT_METADATA`, generic `FINANCIAL_SUMMARY`, `AUDIT_FINDINGS`, and the complete SQLite `LINE_ITEMS` catalog (`temperature=0.0`).
   - **Stage 2 (Execute):** Python `Decimal` validates and executes the plan (filtering by `section`, `account_code_prefix`, `has_account_code`, `include_subtotals`, or `row_uid`, plus Row-Reference Binding Guard).
   - **Stage 3 (Synthesize):** Narrative explanations are bound to verified placeholder tokens (`{{M1}}`, `{{ROW_...}}`).
   - **Stage 4 (Verify / Fail-Closed):** Post-generation equation and token verification checks every figure and percentage (`_PCT_MUL_EQUATION_RE`); on failure after 1 repair attempt, the system falls back to `FALLBACK_DETERMINISTIC_ONLY`.

4. **7-Domain Banking Audit Workbench & Web Studio**
   - Interactive FastAPI + vanilla JS Web UI (`http://127.0.0.1:8000`) with **Audit Chat** (`+ New Chat`, live elapsed timer, inline document upload & preview, Verified Calculation Trace), **Audit Dashboard**, **Cross-Document Compare**, **7-Domain Audit Workbench** (RBI IRAC/NPA, DSCR, Drawing Power, Nostro Aging, Basel CET1, NDTL/CRR/SLR, ALM, AML Smurfing, SoD, US Reg E, India MOC), and **Direct Model Runner**.

---

## Repository Structure

```text
BFSI_Deterministic_Audit_Engine/
├── main.py                        # CLI entry point
├── config.py                      # Relative paths, Decimal currency precision, thresholds
├── requirements.txt               # Core Python dependencies
├── run_bfsi_studio.ps1            # One-command launcher for llama-server (8081) + Web UI (8000)
├── app/                           # FastAPI server (server.py) & Web Studio UI (static/)
├── ingestion/                     # File routing, JSON/CSV/PDF/Image ingestion
├── extraction/                    # PyMuPDF, DoclingOCRAdapter, TableExtractor
├── schemas/                       # Pydantic v2 models, Decimal utilities, normalizer.py
├── validation/                    # 3-layer Input, Extraction, and Financial validation
├── computation/                   # Arithmetic, Aggregation, Balance, Reconciliation, Duplicates
├── audit/                         # Versioned rule registry, profiles, executor, Stage-A precomputation
├── domain_audit/                  # 7-Domain banking calculators, taxonomy router, T-account analysis
├── storage/                       # Versioned SQLite Financial Knowledge Store + migrations
├── querying/                      # Intent classifier, QueryRouter, ZeroTrustQAPipeline
├── integrations/                  # LlamaServerClient (Ministral-3-14B), AuditV4Adapter, MockLLMAdapter
├── reporting/                     # Full JSON audit report builder & terminal formatters
├── samples/                       # Synthetic BFSI test documents (JSON & CSV)
├── tests/                         # Pytest suite (37 tests)
└── docs/                          # System architecture (architecture.md) & running session log (SESSION_CHANGELOG.md)
```

---

## Quick Start (Windows 11, Python 3.12)

### 1. Environment Setup

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
# Optional for Web Studio UI, Docling OCR, and live llama-server client:
pip install fastapi uvicorn httpx pillow python-multipart docling
```

### 2. Run the Web Studio UI

```powershell
# Option A: Launch both llama-server (port 8081) and FastAPI Web UI (port 8000)
.\run_bfsi_studio.ps1

# Option B: Start only the FastAPI Web UI (works standalone with Deterministic Mock mode)
py -3.12 -m uvicorn app.server:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000` in your browser.

### 3. CLI Usage

```powershell
# Ingest & process a statement
py -3.12 main.py ingest --input samples/valid_statement.json
py -3.12 main.py process --document-id STMT001

# View summary & deterministic audit findings
py -3.12 main.py summary --document-id STMT001
py -3.12 main.py audit --document-id STMT001

# Ask evidence-grounded questions
py -3.12 main.py query --document-id STMT001 --question "Does this statement reconcile?"

# Compare two stored documents & export JSON audit report
py -3.12 main.py compare --left BANK_A --right CASHBOOK_CONFLICT
py -3.12 main.py report --document-id STMT001
```

---

## Running Tests

```powershell
py -3.12 -m pytest tests -v
```

Latest verified run: **44 passed, 1 warning in 9.42s**.

---

## Documentation

- [Step-by-Step Manual & Cross-Machine Setup Guide](docs/HOW_TO_RUN.md) — How to run manually, what happens when cloning to another system, and how to run with or without a local GPU/LLM.
- [System Architecture](docs/architecture.md) — Core compute-first flowchart, orthogonal status model, and dependency-aware invalidation.
- [Running Session Documentation](docs/SESSION_CHANGELOG.md) — Chronological engineering log, active services, and verification snapshots.
