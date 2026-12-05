# BFSI Deterministic Audit Studio — Running Session Documentation

> **Project Root:** `c:\Users\Windows 11 Pro\Pictures\COGNIOR\BFSI_Deterministic_Audit_Engine`  
> **Last Updated:** 2026-12-05

---

## 1. Current Active Architecture & Running Services

| Component | Endpoint / Location | Status | Notes |
|---|---|---|---|
| **Web UI & API (`uvicorn`)** | `http://127.0.0.1:8000` | Running (Daemon) | FastAPI app in `app/server.py` |
| **LLM & Vision (`llama-server.exe`)** | `http://127.0.0.1:8081` | Running (Daemon) | `Ministral-3-14B-Reasoning-2512-Q4_K_M.gguf` + `Ministral-3-14B-Reasoning-2512-BF16-mmproj.gguf` |
| **SQLite Knowledge Store** | `data/financial_knowledge.db` | Active | 11-table versioned store (`documents`, `document_versions`, `transactions`, `audit_runs`, `audit_findings`, etc.) |
| **One-Command Launcher** | `run_bfsi_studio.ps1` | Ready | Starts `llama-server.exe` (8081) + `uvicorn` (8000) |

---

## 2. Chronological Changelog (What We Did)

### Phase 1 — End-to-End Pipeline & Web UI Creation
1. **Local Runtime Client & Vision OCR (`integrations/llama_server_client.py`)**
   - Built `LlamaServerClient` for `/health` checks, OpenAI-compatible `/v1/chat/completions`, `[THINK]...[/THINK]` reasoning extraction (`split_think_tags`), and `AuditV4Adapter` integration (`make_auditv4_callable`).
   - Built `VisionOCRAdapter(BaseOCRAdapter)` for multimodal transcription of images and scanned PDFs.
2. **Unified Pipeline Orchestrator (`pipeline/runner.py`, `pipeline/__init__.py`)**
   - Created `BFSIAuditPipeline` connecting Stage 1 (Ingest) → Stage 2 (3-Layer Validation, `Decimal` Precomputation, Deterministic Audit Rules) → Stage 3 (Stage-B Evidence-Grounded Q&A & Cross-Document Comparison) → Stage 4 (Direct Multimodal Chat).
3. **FastAPI Backend & Runtime Manager (`app/server.py`, `app/__init__.py`)**
   - Added `LlamaServerManager` (`start`/`stop`/`status`) and REST endpoints: `/api/status`, `/api/documents`, `/api/pipeline/run-sample`, `/api/pipeline/upload`, `/api/documents/{id}/process`, `/api/documents/{id}/detail`, `/api/documents/{id}/report`, `/api/query`, `/api/compare`, `/api/model/chat`, `/api/eval-images/{filename}`.
4. **Interactive Web UI (`app/static/index.html`, `styles.css`, `app.js`)**
   - Built 4-tab dashboard: **Audit Dashboard**, **Evidence-Grounded Q&A**, **Cross-Document Compare**, and **Direct Model Runner (Text + Vision)**, with live 5s status polling and `AuditV4 Live LLM` vs `Deterministic Mock` toggle.
   - Fixed `[object Object]` rendering for `evidence_refs` in `app.js` found during browser verification.

### Phase 2 — Structured Image Extraction Fix
- **Issue Diagnosed**: Uploading bank statement images (`Untitled.png`) initially yielded `0` parsed transactions (`BAL-002` false variance `46,340.00`) because `TableExtractor.LINE_TXN_RE` expected `YYYY-MM-DD | REF | DESC | DEBIT | CREDIT | BALANCE` with numeric `0.00` instead of `—` dashes.
- **Fixes Applied**:
  - Added `VisionOCRAdapter.extract_structured_document(...)`, `_clean_money_str`, `_normalize_date_str`, and `_parse_structured_vision_json` in `integrations/llama_server_client.py` to emit canonical JSON directly from images (handling Indian/US commas, `₹` symbols, `—` placeholders, and excluding `Opening Balance` / `Transaction Totals` summary rows while preserving duplicate rows).
  - Wired `extract_structured_document` into `DocumentIngestionService.process_file` (`ingestion/document_ingestion.py`).
  - Updated `TableExtractor.parse_transaction_lines` (`extraction/table_extractor.py`) to accept `-`, `—`, and `–` placeholders in Debit/Credit columns.

### Phase 3 — Upgrade to `Ministral-3-14B-Reasoning-2512-GGUF` (Q4_K_M) + Intent Model + Image Preprocessing
- **Issue Diagnosed**: The 8B model misclassified row 10 (`Monthly Account Maintenance Fee`, `590.00`) of `coastal.png` into the Credit column instead of Debit, causing a `1,180.00` closing balance variance.
- **Fixes Applied**:
  - Downloaded `Ministral-3-14B-Reasoning-2512-Q4_K_M.gguf` (8.24 GB) and `Ministral-3-14B-Reasoning-2512-BF16-mmproj.gguf` (879 MB) from `mistralai/Ministral-3-14B-Reasoning-2512-GGUF` into `ministral3_14b_reasoning_gguf/`.
  - Removed the previous `banking_ministral3_audit_v4_gguf/` directory (preserving `chat_template.jinja` and `system_prompt_bfsi.txt` in `ministral3_14b_reasoning_gguf/`).
  - Wired **Ministral-3-14B-Reasoning-2512** as the **intent-defining model**:
    - Added `LlamaServerClient.classify_intent(...)` and `make_intent_callable(...)`.
    - Updated `QueryUnderstanding.parse` (`querying/query_understanding.py`), `QueryRouter.route_and_retrieve` (`querying/query_router.py`), and `BFSIAuditPipeline.query_document` (`pipeline/runner.py`) to classify user intent with the 14B model after deterministic safety guardrails (`UNSUPPORTED_PATTERNS` and `document_id` checks), with seamless fallback to deterministic rules if offline.
  - Hardened Vision OCR for noisy/low-res images via `preprocess_image_to_data_url` (Pillow EXIF transpose, LANCZOS upscaling for `< 1400px`, contrast `1.15x`, sharpness `1.20x`).

### Phase 4 — Docling Extraction Integration (`DoclingOCRAdapter`)
- Installed `docling` (`2.156.0`, with `docling-parse`, `docling-ibm-models`, `rapidocr`) in Python 3.12 without altering PyTorch `2.12.0.dev+cu128`.
- Created `extraction/docling_adapter.py` (`DoclingOCRAdapter(BaseOCRAdapter)`):
  - Uses `DocumentConverter` (RapidOCR + TableFormer) to extract layout-accurate Markdown and tables from images and scanned/complex PDFs.
  - Pairs Docling's extracted Markdown with **Ministral-3-14B-Reasoning-2512** (when online) for canonical JSON structuring (`docling:ministral3_14b`), with a deterministic Markdown table fallback (`docling:deterministic_table`) when offline.
- Wired `DoclingOCRAdapter` into `BFSIAuditPipeline` (`pipeline/runner.py`) and `DocumentIngestionService` (`ingestion/document_ingestion.py`, including scanned/0-txn PDF fallback).

### Phase 5 — 7-Domain Banking Audit & Financial Analysis Engine (US, EU & India)
- Created `domain_audit/calculators.py` with 12 deterministic Python `Decimal` calculators covering:
  1. Credit Risk: `compute_rbi_irac_npa`, `compute_dscr_and_covenant`, `compute_drawing_power`
  2. GL & Treasury: `analyze_nostro_aging`, `compute_accrued_interest`
  3. Capital & Liquidity: `compute_basel_cet1`, `compute_ndtl_crr_slr`, `analyze_alm_buckets`
  4. AML/KYC: `detect_structuring_smurfing`
  5. Internal Controls: `check_sod_conflicts`
  6. Statutory Reporting: `check_reg_e_timelines` (US Reg E), `compute_moc_reversal` (India MOC)
- Created `domain_audit/taxonomy_router.py` (`TAXONOMY_CATALOG`, `BankingAuditTaxonomyEngine`) with all 7 domains (including Cross-Cutting Meta-Tasks: 5C Observation Drafting, Management Response Evaluation, Golden Thread Mapping, and Sampling/Audit Program Generation).
- Added `/api/taxonomy/catalog` and `/api/taxonomy/analyze` in `app/server.py`, plus the **7-Domain Audit Workbench** tab in `app/static/index.html` and `app/static/app.js`.
- Added `tests/test_domain_taxonomy_engine.py`; full suite passes (**27 passed**).

### Phase 6 — Prompt-Routed Audit Chat UI (`+ New Chat`, Live Timer, Inline Upload)
- Added `BFSIAuditPipeline.chat_turn(...)` (`pipeline/runner.py`) and `POST /api/chat` (`app/server.py`) for prompt-driven routing:
  - Uploads & ingests any attached document, executes Stage-A precomputation, and persists verified results in SQLite.
  - Routes statement/reconciliation prompts through `Ministral-3-14B` intent classification → `QueryRouter` (stored SQLite data) → `Ministral-3-14B` grounded explanation, and routes 7-Domain regulatory prompts through `BankingAuditTaxonomyEngine`.
- Updated `app/static/index.html`, `styles.css`, and `app.js` to make **Audit Chat** the primary tab with **`+ New Chat`**, a live **`⏱ Time Elapsed`** button/toggle, inline **`📎 Upload Doc`**, and collapsible stored-data JSON & `[THINK]` reasoning.

### Phase 7 — Unstructured / T-Account Income & Expenditure Support
- Upgraded `_clean_money_str` (`integrations/llama_server_client.py`) to normalize OCR space-separated decimals (`90,000 00` → `90000.00`) and distinguish blank cells (`NULL`) from explicit `0.00` / `00.00`.
- Added side-by-side T-account (`income_items[]` / `expenditure_items[]`) extraction and `INCOME_EXPENDITURE_AUDIT` profile (`audit/audit_profiles.py`).
- Created `domain_audit/income_expenditure.py` (`analyze_income_expenditure`) computing exact `Decimal` Footing & Surplus Distortion, Null vs Zero & Space-Decimal Impact, Contra-Entry Salary Stripping, Opaque Lump-Sum Concentration, and Bank Reconcilability (`MISSING_CASH_BASIS`) + Revenue-Leakage flags.
- Wired automatic `income_expenditure_statement` routing into `BFSIAuditPipeline.ingest_and_process` and `BFSIAuditPipeline.chat_turn`.

### Phase 8 — Zero-Trust, Fail-Closed Audit Architecture Upgrade
- **Phase 1 (Typed Model & Normalizer):** Added `DocumentProfile`, `AuditStatus.NOT_APPLICABLE`, `ProcessingStatus.NEEDS_HUMAN_REVIEW`, `schemas/normalizer.py` (`normalize_amount`, `extract_account_code`, `is_subtotal_description`, `classify_document_profile`), and OCR quarantine checks in `validation/extraction_validator.py`.
- **Phase 2 (Hardened `Decimal` Rules):** Standardized `variance_direction`, added `RUN-001`, `SUB-001` (subtotal double-count guard), `CON-001` (contra-entry detection), `NOT_APPLICABLE` `BAL-002` for non-bank profiles, and explicit `calculated_net_movement` / `reported_net_movement_implied` / `net_movement_distortion` in `FinancialSummary`.
- **Phase 3 & 4 (4-Stage Zero-Trust Q&A + `qa_audit_logs`):** Created `querying/zero_trust_qa.py` (`ZeroTrustQAPipeline`, `validate_query_plan`, `execute_query_plan`, `resolve_placeholders`, `verify_generated_prose`, `build_deterministic_fallback_report`), added `/api/qa/zero-trust` and `/api/qa/logs` in `app/server.py`, and added the expandable **Verified Calculation Trace** drawer in `app/static/app.js`.
- **Phase 5 (Suites A–D):** Added `tests/test_zero_trust_suite.py`; full suite passes (**34 passed**).

### Phase 9 — Dynamic Zero-Trust Q&A Refactor & General-Purpose `account_code` Filtering
- **Issue Diagnosed:** Ad-hoc audit queries (such as grouping `130`-series treasury head codes, computing their share of `Income #6`, and comparing coded vs. uncoded lines in `Expenditure #6–#17`) previously failed when `chat_turn` routed to hardcoded `VERIFIED_INCOME_EXPENDITURE_ANALYSIS` summary blobs (`footing_and_surplus`, `lump_sum_concentration`, `contra_and_operating_ratios`) and when `extract_account_code` missed `/` vs `-` delimiters or codes glued to text.
- **Fixes Applied:**
  - **General-Purpose Head-Code Parsing (`schemas/normalizer.py`, `schemas/transaction.py`, `storage/database.py`, `storage/transaction_repository.py`):** Updated `_HEAD_CODE_RE` and `extract_account_code` to return `(clean_description, account_code, account_code_prefix)` across both `/` and `-` delimiters (e.g., `Charges130/131`, `Consumbles/130/135`, `charges130-139`, `Payments290/297`, `Drugs&Medicines 210-212`) while storing `None` for uncoded rows (`Internet Charges`, `Traveling allowances`), and added `account_code_prefix` column migration on `transactions`.
  - **Removed Hardcoded Q&A Summary Blobs (`pipeline/runner.py`, `querying/zero_trust_qa.py`):** Removed the `VERIFIED_INCOME_EXPENDITURE_ANALYSIS` Q&A shortcut from `chat_turn` and routed non-`BANK_STATEMENT` documents through `ZeroTrustQAPipeline`. `_plan_with_llm` now receives only `DOCUMENT_METADATA`, generic `FINANCIAL_SUMMARY`, `AUDIT_FINDINGS`, and the complete `LINE_ITEMS` catalog from SQLite.
  - **Dynamic Executor & Strict Verifier (`querying/zero_trust_qa.py`):** Added `account_code_prefix`, `has_account_code`, and `include_subtotals` filters to `select_rows` in `execute_query_plan`; added Row-Reference Binding Guard (`_ROW_REF_RE`) to `validate_query_plan` so row-specific questions must bind to explicit `row_uid` references; and added precision-aware percentage/multiplication equation checking (`_PCT_MUL_EQUATION_RE`) to `verify_generated_prose`.
  - **Tests (`tests/test_zero_trust_suite.py`, `tests/test_income_expenditure.py`):** Added `test_account_code_parser_unit_cases`, `test_test7_dynamic_query_and_unseen_210_series`, and `test_verifier_rejects_broken_130_output_and_row_binding_violation`; full suite passes (**37 passed**).

---

## 3. Verification Snapshot

- **Pytest Suite (`py -3.12 -m pytest tests -v`)**: **37 passed, 1 warning in 7.75s** (Suites A–D + account_code parser, dynamic Test 7 & unseen 210-series, verifier/row-binding rejection + all prior tests).
- **Live 14B Intent Test (`STMT001`, `"How much money came into the account in total?"`)**:
  - `intent_source`: `ministral3_14b_intent` | `query_category`: `SUMMARY_RETRIEVAL` | `mode`: `auditv4_live` | `result_status`: `PASS` (`₹45,500.50`).
- **Live 14B Vision OCR Test (`COASTAL v4`, `coastal.png`, `BANK_STATEMENT_INTEGRITY`)**:
  - 10/10 transactions extracted accurately (`IMG_0010` `Monthly Account Maintenance Fee` = `Dr=590.00, Cr=0.00`).
  - `QUAL-001`: `PASS` | `BAL-001`: `PASS` | `BAL-002`: `PASS` (`0.00` variance) | `BAL-003`: `PASS` | `DUP-001`: `FAIL` (detected the intentional `₹4,500.00` `POS-3319` duplicate).

---

## 4. What We Are Doing / Next Focus Areas

- [x] Running 14B Q4_K_M + BF16 mmproj on `127.0.0.1:8081` and Web Studio on `127.0.0.1:8000`
- [x] Intent classification routed through `Ministral-3-14B-Reasoning-2512`
- [x] Running documentation initialized in `docs/SESSION_CHANGELOG.md`
- [ ] **Next (as needed):** Test with degraded/skewed/low-contrast real-world statement scans to tune OpenCV deskewing/adaptive thresholding in `preprocess_image_to_data_url`, and add multi-page scanned PDF structured JSON extraction if needed.
