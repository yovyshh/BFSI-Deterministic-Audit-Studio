# System Architecture — BFSI Compute-First Financial Intelligence & Audit Engine

## Core Philosophy

**COMPUTE FIRST -> STORE VERIFIED RESULTS -> UNDERSTAND THE QUESTION -> RETRIEVE EVIDENCE -> GENERATE THE ANSWER**

All financial arithmetic (`Python Decimal`), balance reconciliation, running-balance verification, duplicate detection, and audit rule execution occur **deterministically during Stage A (Document Ingestion & Precomputation)** and are persisted in SQLite with full version history and dependency-aware invalidation.

During **Stage B (Question Answering)**, the Query Router retrieves verified precomputed results (or executes controlled, logged on-demand `Decimal` calculations) and supplies grounded evidence to **Ministral 3 AuditV4** (or `MockLLMAdapter`), which explains the verified results without ever computing or altering financial figures.

## End-to-End Architecture Diagram

![BFSI Deterministic Audit Studio — Zero-Trust Pipeline Architecture](pipeline_architecture.png)

## End-to-End Architecture Flowchart

```mermaid
flowchart TD
    U[Document Upload: JSON / CSV / Digital PDF / Scan] --> R[Document Router & Extractors]
    R --> N[Canonical Pydantic Normalization]
    N --> V[3-Layer Validation: Input / Extraction / Financial]
    V --> C[Deterministic Computation Engine - Python Decimal]
    C --> A[Versioned Audit Rule Engine & Profiles]
    A --> DB[(SQLite Financial Knowledge Store - 11 Tables)]

    Q[User Question] --> QU[Query Understanding & Intent Classification]
    QU --> QR{Query Router}
    QR -->|Summary / Audit / Txns| RET[Result Retriever - Current Non-Stale Only]
    QR -->|What-If / Date Range| ODC[On-Demand Deterministic Calculator]
    QR -->|Compare Docs| CMP[Cross-Document Matching Engine]
    QR -->|Clarify / Unsupported| SAFE[Safe Refusal / Clarification]

    RET --> CB[Evidence & Context Builder]
    ODC --> CB
    CMP --> CB
    SAFE --> CB
    DB --> RET
    DB --> ODC
    DB --> CMP

    CB --> LLM[AuditV4 Adapter / MockLLM]
    LLM --> ANS[Evidence-Grounded Answer JSON]
```

## Orthogonal Status Model

1. **ExtractionStatus**: `ACCEPTABLE` | `AMBIGUOUS` | `INVALID`
2. **DataQualityStatus**: `COMPLETE` | `INCOMPLETE` | `REQUIRES_REVIEW`
3. **AuditStatus**: `PASS` | `FAIL` | `REVIEW` | `NOT_RUN`

A document whose math reconciles (`variance == 0.00`) while its extraction is `AMBIGUOUS` (e.g., low OCR confidence or `[ILLEGIBLE]` markers) **retains its uncertainty** and is marked `REVIEW`, never silently `PASS`.

## Dependency-Aware Result Invalidation

When an existing `document_id` is re-ingested or corrected:
1. A new immutable row is inserted into `document_versions` (`version = prev + 1`).
2. All prior `audit_runs`, `financial_summaries`, `audit_findings`, and `computed_metrics` for that document are marked `is_current = 0` with an `invalidated_at_utc` timestamp and `invalidation_reason`.
3. Historical runs remain queryable for audit traceability, while `ResultRetriever` refuses to serve invalidated results until the new version is processed.
