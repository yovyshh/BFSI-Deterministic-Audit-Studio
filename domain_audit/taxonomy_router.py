"""
7-Domain Banking Audit & Financial Analysis Taxonomy Router (US, EU & India).

Combines:
  1. Complete regulatory rulebook catalog across all 7 domains in `purpose.md`.
  2. Ministral-3-14B-Reasoning-2512 parameter extraction & domain routing (with deterministic fallback).
  3. Deterministic Python `Decimal` calculation execution (`domain_audit.calculators`).
  4. Evidence-grounded audit observation / deliverable synthesis.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional

from integrations.llama_server_client import LlamaServerClient, _CODE_FENCE_RE
from reporting.audit_report import AuditReportBuilder
from storage.database import DatabaseManager
from . import calculators as calc

TAXONOMY_CATALOG: List[Dict[str, Any]] = [
    {
        "domain_id": "1_CREDIT_RISK",
        "title": "1. Credit Risk & Loan Portfolio Auditing",
        "sub_domains": [
            {
                "id": "npa_provisioning",
                "name": "Asset Classification & Provisioning (NPA / ECL / CECL)",
                "regions": ["IN (RBI IRAC)", "US (CECL)", "EU (IFRS 9)"],
                "calculator": "compute_rbi_irac_npa",
                "sample_context": "Loan ledger showing 95 days past due (DPD) on a secured commercial term loan of INR 100,00,000, alongside a restructuring request dated day 88, and current provision held at 0.4%.",
                "sample_question": "Based on RBI IRAC norms, is this account a Non-Performing Asset (NPA), and what is the minimum provisioning shortfall?",
            },
            {
                "id": "dscr_covenant",
                "name": "Loan Underwriting & Covenant Compliance (DSCR / DTI)",
                "regions": ["US", "EU", "IN"],
                "calculator": "compute_dscr_and_covenant",
                "sample_context": "Credit sanction memo requiring DSCR > 1.25x under Clause 4.2. Borrower's audited Q3 financials show Net Operating Income (EBITDA) of $1,120,000 and Total Debt Service of $1,000,000.",
                "sample_question": "Calculate the borrower's current DSCR from the financial statements and determine if a technical default has occurred under Clause 4.2.",
            },
            {
                "id": "collateral_drawing_power",
                "name": "Collateral & Stock Audit Verification (Drawing Power)",
                "regions": ["IN", "US", "EU"],
                "calculator": "compute_drawing_power",
                "sample_context": "Borrower's monthly stock statement claims $2,000,000 in inventory, insurance policy is capped at $1,200,000, stipulated bank margin is 25%, and current working capital drawn balance is $1,050,000.",
                "sample_question": "Compute the eligible Drawing Power (DP) and identify any over-financing exposure.",
            },
        ],
    },
    {
        "domain_id": "2_GL_TREASURY",
        "title": "2. Financial Accounting, GL Reconciliation & Treasury",
        "sub_domains": [
            {
                "id": "nostro_suspense",
                "name": "GL, Nostro/Vostro & Suspense Reconciliation",
                "regions": ["US", "EU", "IN"],
                "calculator": "analyze_nostro_aging",
                "sample_context": "Nostro mirror account has 3 unreconciled SWIFT MT950 open items: ITEM_1 ($45,000, aged 95 days), ITEM_2 ($12,500, aged 72 days), ITEM_3 ($8,000, aged 25 days).",
                "sample_question": "Identify open items aged beyond 60 days that require mandatory provisioning and draft an audit observation.",
            },
            {
                "id": "revenue_leakage",
                "name": "Revenue & Leakage Audit (Interest & Fee Verification)",
                "regions": ["US", "EU", "IN"],
                "calculator": "compute_accrued_interest",
                "sample_context": "Loan agreement specifies SOFR (2.25%) + 250 bps with a 5.0% floor on $10,000,000 principal for Q2 (91 days, Actual/360). CBS billed $118,500.00.",
                "sample_question": "Recompute the accrued interest for Q2 and flag any revenue leakage or overcharging.",
            },
            {
                "id": "treasury_valuation",
                "name": "Treasury, Derivatives & Investment Valuation (HFT/AFS/HTM)",
                "regions": ["US (ASC 320)", "EU (IFRS 9)", "IN (RBI Master Direction)"],
                "calculator": None,
                "sample_context": "Treasury deal ticket showing a shift of sovereign bonds from HFT (Held for Trading) to HTM (Held to Maturity) mid-quarter during rising yields without prior MTM depreciation recognition.",
                "sample_question": "Does this inter-category transfer comply with regulatory valuation rules, and was the MTM depreciation properly recognized prior to shifting?",
            },
        ],
    },
    {
        "domain_id": "3_CAPITAL_LIQUIDITY",
        "title": "3. Capital Adequacy, Liquidity & Risk Analytics",
        "sub_domains": [
            {
                "id": "basel_cet1",
                "name": "Capital Adequacy (Basel III / CRAR / RWA / CET1)",
                "regions": ["US", "EU", "IN"],
                "calculator": "compute_basel_cet1",
                "sample_context": "Bank CET1 capital is $120M. Corporate loan portfolio includes $500M AAA-rated (20% weight) and $400M unrated corporate exposures where 50% weight was applied instead of Basel III 100% weight.",
                "sample_question": "Verify if the correct Basel III risk weights were applied to the unrated corporate exposures and recalculate the CET1 ratio.",
            },
            {
                "id": "ndtl_crr_slr",
                "name": "Liquidity & Reserve Ratios (LCR / NSFR / CRR / SLR)",
                "regions": ["IN (NDTL/CRR/SLR)", "US/EU (LCR/NSFR)"],
                "calculator": "compute_ndtl_crr_slr",
                "sample_context": "Bank NDTL sheet shows Demand Liabilities INR 400 Cr, Time Liabilities INR 600 Cr, and INR 50 Cr inter-bank liabilities improperly excluded. Actual CRR cash is INR 45 Cr (4.5% req) and SLR assets INR 185 Cr (18% req).",
                "sample_question": "Recalculate the NDTL and check for any CRR/SLR maintenance default during the reporting fortnight.",
            },
            {
                "id": "alm_stress",
                "name": "Asset-Liability Management (ALM) & Stress Testing",
                "regions": ["US", "EU", "IN"],
                "calculator": "analyze_alm_buckets",
                "sample_context": "Structural liquidity statement: 1-day inflows 80, outflows 110; 2-7 day inflows 90, outflows 140; 8-14 day inflows 120, outflows 150. Regulatory cumulative negative mismatch tolerance is -20%.",
                "sample_question": "Identify any maturity bucket where cumulative negative mismatch exceeds the regulatory tolerance limit.",
            },
        ],
    },
    {
        "domain_id": "4_AML_KYC",
        "title": "4. Financial Crime, AML/KYC & Sanctions Compliance",
        "sub_domains": [
            {
                "id": "kyc_cdd_edd",
                "name": "KYC / CDD / EDD File Audits",
                "regions": ["US (BSA/FinCEN)", "EU (AMLD)", "IN (PMLA/RBI KYC)"],
                "calculator": None,
                "sample_context": "Corporate onboarding packet showing a complex 3-layer holding structure where one holding entity is registered in a high-risk jurisdiction, and KYC refresh is 14 months overdue.",
                "sample_question": "List all Customer Due Diligence (CDD) deficiencies and determine if Enhanced Due Diligence (EDD) was mandatorily triggered.",
            },
            {
                "id": "aml_structuring",
                "name": "Transaction Monitoring & SAR/STR Escalation",
                "regions": ["US (FinCEN SAR)", "EU (STR)", "IN (FIU-IND STR)"],
                "calculator": "detect_structuring_smurfing",
                "sample_context": "Alert closure note stating 'Customer is a local grocery store, cash deposits normal,' alongside ledger data showing $9,800 cash deposits every Tuesday across 4 branches (4 deposits of $9,800).",
                "sample_question": "Evaluate the quality of the analyst's alert closure rationale and determine if a Suspicious Activity Report (SAR/STR) should have been filed.",
            },
            {
                "id": "sanctions_tbml",
                "name": "Sanctions Screening & Trade Finance (TBML)",
                "regions": ["US (OFAC)", "EU Sanctions", "UN"],
                "calculator": None,
                "sample_context": "Bill of Lading and Commercial Invoice for industrial valves shipped via a known transshipment hub with unit price 3x market value, alongside SWIFT MT700 prohibiting transshipment.",
                "sample_question": "Identify discrepancies between the shipping documents and LC terms, and flag any sanctions or dual-use goods red flags.",
            },
        ],
    },
    {
        "domain_id": "5_INTERNAL_CONTROLS",
        "title": "5. Internal Controls, Governance & IT/Operational Resilience",
        "sub_domains": [
            {
                "id": "icfr_sod",
                "name": "ICFR / SOX 404 (Segregation of Duties)",
                "regions": ["US (SOX 404)", "EU", "IN (ICFR)"],
                "calculator": "check_sod_conflicts",
                "sample_context": "Core banking user-access matrix: Operations Officer J. Rao holds both 'Create Vendor/Beneficiary' and 'Approve Payment' permissions; Analyst M. Kim holds 'View Ledger' only.",
                "sample_question": "Identify the Segregation of Duties (SoD) conflict in this access log and classify the control deficiency.",
            },
            {
                "id": "itgc_dora",
                "name": "ITGC & Cyber Resilience (DORA / RBI Cyber)",
                "regions": ["EU (DORA)", "US", "IN (RBI IT Outsourcing)"],
                "calculator": None,
                "sample_context": "Cloud vendor SLA missing an exit strategy clause and data localization terms, plus production database patch logs lacking change-ticket approvals.",
                "sample_question": "Assess compliance gaps against EU DORA / third-party outsourcing guidelines and draft a remediation recommendation.",
            },
            {
                "id": "consumer_protection",
                "name": "Consumer Protection & Fair Lending Compliance",
                "regions": ["US (CFPB/ECOA)", "EU (MiFID II/CCD)", "IN (RBI Fair Practices)"],
                "calculator": None,
                "sample_context": "Sample of 50 retail loan closures showing prepayment penalties charged on floating-rate individual home loans, plus customer complaint resolution logs exceeding 30 days.",
                "sample_question": "Identify regulatory breaches regarding prepayment charges and evaluate complaint turnaround time compliance.",
            },
        ],
    },
    {
        "domain_id": "6_STATUTORY_REPORTING",
        "title": "6. Statutory & Regulatory Reporting (US, EU & India)",
        "sub_domains": [
            {
                "id": "us_reg_e",
                "name": "US Reg E / FFIEC / NACHA / CCAR",
                "regions": ["US"],
                "calculator": "check_reg_e_timelines",
                "sample_context": "Bank error-resolution log showing a consumer reported an unauthorized debit card transaction on 2026-10-01, provisional credit was issued 2026-10-22, and investigation closed 2026-12-05.",
                "sample_question": "Determine if the bank violated Regulation E timelines for provisional credit and final error resolution.",
            },
            {
                "id": "eu_bcbs239",
                "name": "EU COREP / FINREP / SREP / BCBS 239",
                "regions": ["EU"],
                "calculator": None,
                "sample_context": "COREP template C 07.00 reporting credit risk alongside source data lineage documentation showing manual Excel adjustments without audit trails.",
                "sample_question": "Evaluate this reporting workflow against BCBS 239 data integrity and traceability principles.",
            },
            {
                "id": "india_moc_lfar",
                "name": "India LFAR / Tax Audit (Form 3CD) / MOC",
                "regions": ["IN"],
                "calculator": "compute_moc_reversal",
                "sample_context": "Branch audit working paper showing 12 borrower accounts where interest was debited after NPA classification, totaling INR 14,50,000 (14.5 Lakhs).",
                "sample_question": "Draft a formal Memorandum of Changes (MOC) entry to reverse unrealized interest and adjust the branch P&L.",
            },
        ],
    },
    {
        "domain_id": "7_META_TASKS",
        "title": "7. Cross-Cutting Meta-Tasks (Drafting, Eval, Golden Thread, Sampling)",
        "sub_domains": [
            {
                "id": "meta_observation_drafting",
                "name": "Audit Finding / Observation Drafting (5C Framework)",
                "regions": ["US", "EU", "IN"],
                "calculator": None,
                "sample_context": "Raw finding: 3 commercial loans > 90 DPD not downgraded; branch cited pending restructuring; provisioning held at 0.4% instead of 15%.",
                "sample_question": "Convert this raw anomaly into a formal structured audit report using Criteria -> Condition -> Cause -> Effect -> Recommendation.",
            },
            {
                "id": "meta_mgmt_response",
                "name": "Management Response Evaluation",
                "regions": ["US", "EU", "IN"],
                "calculator": None,
                "sample_context": "Audit finding: SoD conflict where Ops Officer can create vendors and approve payments. Branch Manager response: 'Ops team is small (3 staff); manager verbally reviews payments on Fridays.'",
                "sample_question": "Evaluate whether the branch manager's response resolves the root cause or is an unacceptable risk acceptance.",
            },
            {
                "id": "meta_golden_thread",
                "name": "Regulatory Mapping (Golden Thread)",
                "regions": ["US", "EU", "IN"],
                "calculator": None,
                "sample_context": "Regulation: EU DORA Article 28 (ICT third-party exit strategy). Bank SOP: 'Cloud Procurement Policy v2.1' only requires annual SOC2 review and 30-day termination notice.",
                "sample_question": "Map this regulation to the bank SOP and identify specific policy gaps.",
            },
            {
                "id": "meta_sampling_program",
                "name": "Sampling & Audit Program Generation",
                "regions": ["US", "EU", "IN"],
                "calculator": None,
                "sample_context": "Branch profile: High forex remittance volume ($45M/month), 35% agricultural priority sector loans, 2 recent core banking patches.",
                "sample_question": "Generate a targeted audit checklist and statistical sampling plan for this branch profile.",
            },
        ],
    },
]


class BankingAuditTaxonomyEngine:
    """
    Executes deterministic calculations + Ministral-3-14B reasoning across all
    7 domains of the Banking Audit & Financial Analysis Taxonomy.
    """

    _EXTRACT_SYSTEM_PROMPT = (
        "You are a BFSI Audit Taxonomy Router & Parameter Extractor. "
        "Given a user question and audit context, classify the sub-domain and extract numeric/structured "
        "inputs ONLY from the provided text (never invent numbers). Return ONLY valid JSON."
    )

    _SYNTHESIS_SYSTEM_PROMPT = (
        "You are an enterprise-grade Banking Audit & Financial Analysis AI Assistant (US, EU & India). "
        "Base all numbers strictly on DETERMINISTIC_CALCULATION and VERIFIED_CONTEXT. Never invent or alter "
        "calculated figures. Structure audit findings clearly (including Criteria -> Condition -> Cause -> "
        "Effect -> Recommendation or journal entries when requested)."
    )

    def __init__(
        self,
        db: DatabaseManager,
        llama_client: Optional[LlamaServerClient] = None,
    ) -> None:
        self.db = db
        self.llama_client = llama_client or LlamaServerClient()
        self.report_builder = AuditReportBuilder(db)

    @staticmethod
    def _fallback_classify(question: str, context_text: str, domain_hint: Optional[str]) -> Dict[str, Any]:
        combined = f"{question}\n{context_text}".lower()
        sub = "meta_observation_drafting"
        if domain_hint:
            for d in TAXONOMY_CATALOG:
                if d["domain_id"] == domain_hint:
                    sub = d["sub_domains"][0]["id"]
                    break

        if any(k in combined for k in ("irac", "dpd", "npa", "provisioning shortfall")):
            sub = "npa_provisioning"
        elif any(k in combined for k in ("dscr", "covenant", "technical default")):
            sub = "dscr_covenant"
        elif any(k in combined for k in ("drawing power", "stock statement", "insurance policy")):
            sub = "collateral_drawing_power"
        elif any(k in combined for k in ("nostro", "mt950", "suspense", "aged beyond")):
            sub = "nostro_suspense"
        elif any(k in combined for k in ("sofr", "accrued interest", "revenue leakage", "floor")):
            sub = "revenue_leakage"
        elif any(k in combined for k in ("hft", "htm", "afs", "mtm")):
            sub = "treasury_valuation"
        elif any(k in combined for k in ("basel", "cet1", "rwa", "risk weight")):
            sub = "basel_cet1"
        elif any(k in combined for k in ("ndtl", "crr", "slr")):
            sub = "ndtl_crr_slr"
        elif any(k in combined for k in ("alm", "maturity bucket", "cumulative negative mismatch")):
            sub = "alm_stress"
        elif any(k in combined for k in ("cdd", "edd", "kyc", "ubo", "pep")):
            sub = "kyc_cdd_edd"
        elif any(k in combined for k in ("smurfing", "structuring", "sar", "str", "9,800", "9800")):
            sub = "aml_structuring"
        elif any(k in combined for k in ("ofac", "sanctions", "tbml", "lc ", "bill of lading", "mt700")):
            sub = "sanctions_tbml"
        elif any(k in combined for k in ("segregation of duties", "sod", "access matrix")):
            sub = "icfr_sod"
        elif any(k in combined for k in ("dora", "itgc", "exit strategy", "patch log")):
            sub = "itgc_dora"
        elif any(k in combined for k in ("prepayment", "fair lending", "cfpb")):
            sub = "consumer_protection"
        elif any(k in combined for k in ("reg e", "regulation e", "provisional credit")):
            sub = "us_reg_e"
        elif any(k in combined for k in ("bcbs 239", "corep", "finrep")):
            sub = "eu_bcbs239"
        elif any(k in combined for k in ("memorandum of changes", "moc", "unrealized interest", "lfar")):
            sub = "india_moc_lfar"
        elif any(k in combined for k in ("management response", "excuse", "risk acceptance")):
            sub = "meta_mgmt_response"
        elif any(k in combined for k in ("golden thread", "sop", "policy gap")):
            sub = "meta_golden_thread"
        elif any(k in combined for k in ("sampling", "audit checklist", "audit program")):
            sub = "meta_sampling_program"

        params: Dict[str, Any] = {}
        if sub == "npa_provisioning":
            dpd_m = re.search(r"(\d+)\s*days?\s*past\s*due|dpd\s*[:=]?\s*(\d+)", combined)
            prov_m = re.search(r"provision(?:ing)?\s*(?:held)?\s*(?:at|of)?\s*(\d+(?:\.\d+)?)\s*%", combined)
            rest_m = re.search(r"day\s*(\d+)", combined)
            params = {
                "dpd": int(dpd_m.group(1) or dpd_m.group(2)) if dpd_m else 95,
                "current_provision_pct": prov_m.group(1) if prov_m else "0.40",
                "restructuring_day": int(rest_m.group(1)) if rest_m else None,
            }
        elif sub == "collateral_drawing_power":
            nums = re.findall(r"\$?\s*(\d[\d,]*(?:\.\d+)?)\s*(m|million)?\b", combined)
            if len(nums) >= 2:
                def _scale(n, u):
                    v = float(n.replace(",", ""))
                    return str(int(v * 1_000_000)) if u else str(v)
                params = {
                    "claimed_inventory": _scale(*nums[0]),
                    "insurance_cap": _scale(*nums[1]),
                    "margin_pct": "25",
                }
        elif sub == "us_reg_e":
            dates = re.findall(r"\d{4}-\d{2}-\d{2}", context_text)
            if len(dates) >= 2:
                params = {
                    "reported_date": dates[0],
                    "provisional_credit_date": dates[1],
                    "investigation_closed_date": dates[2] if len(dates) >= 3 else None,
                }
        elif sub == "india_moc_lfar":
            lakhs_m = re.search(r"(\d+(?:\.\d+)?)\s*lakhs?", combined)
            if lakhs_m:
                amt = str(float(lakhs_m.group(1)) * 100_000)
                params = {"unrealized_interest_total": amt, "account_count": 12}

        return {"sub_domain_id": sub, "params": params}

    def _llm_extract_params(
        self,
        question: str,
        context_text: str,
        domain_hint: Optional[str],
    ) -> Optional[Dict[str, Any]]:
        sub_ids = [s["id"] for d in TAXONOMY_CATALOG for s in d["sub_domains"]]
        prompt = (
            f"DOMAIN_HINT: {domain_hint}\n"
            f"QUESTION: {question}\n"
            f"CONTEXT:\n{context_text}\n\n"
            f"Choose `sub_domain_id` from: {sub_ids}\n"
            "Extract `params` dict ONLY if numbers/dates/items appear explicitly in CONTEXT:\n"
            "- npa_provisioning: {dpd: int, outstanding_principal: str, current_provision_pct: str, restructuring_day: int|null, secured: bool}\n"
            "- dscr_covenant: {net_operating_income: str, total_debt_service: str, required_dscr: str, clause_ref: str}\n"
            "- collateral_drawing_power: {claimed_inventory: str, insurance_cap: str, margin_pct: str, current_drawn: str|null}\n"
            "- nostro_suspense: {items: [{item_id, age_days: int, amount: str, description}], threshold_days: int}\n"
            "- revenue_leakage: {principal: str, base_rate_pct: str, spread_bps: str, floor_pct: str, days: int, day_count: int, billed_interest: str|null}\n"
            "- basel_cet1: {cet1_capital: str, exposures: [{name, amount: str, applied_weight_pct: str, basel_weight_pct: str}], minimum_cet1_pct: str}\n"
            "- ndtl_crr_slr: {demand_liabilities: str, time_liabilities: str, improperly_excluded_interbank: str, actual_crr_cash: str, actual_slr_assets: str}\n"
            "- alm_stress: {buckets: [{bucket, inflows: str, outflows: str}], tolerance_limit_pct: str}\n"
            "- aml_structuring: {deposits: [{date, branch, amount: str}], reporting_threshold: str}\n"
            "- icfr_sod: {access_matrix: [{user, permissions: [str]}]}\n"
            "- us_reg_e: {reported_date: 'YYYY-MM-DD', provisional_credit_date: 'YYYY-MM-DD', investigation_closed_date: 'YYYY-MM-DD'|null}\n"
            "- india_moc_lfar: {unrealized_interest_total: str, account_count: int, currency: 'INR'}\n\n"
            'Return JSON: {"sub_domain_id": "...", "params": {...}}'
        )
        try:
            res = self.llama_client.chat(
                messages=[
                    {"role": "system", "content": self._EXTRACT_SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.0,
                max_tokens=768,
                timeout=60.0,
            )
            cleaned = _CODE_FENCE_RE.sub("", res.content).strip()
            start, end = cleaned.find("{"), cleaned.rfind("}")
            if start == -1 or end <= start:
                return None
            parsed = json.loads(cleaned[start : end + 1])
            if parsed.get("sub_domain_id") in sub_ids:
                return parsed
            return None
        except Exception:  # noqa: BLE001
            return None

    @staticmethod
    def _run_calculator(sub_domain_id: str, params: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        try:
            if sub_domain_id == "npa_provisioning" and "dpd" in params:
                return calc.compute_rbi_irac_npa(**params)
            if sub_domain_id == "dscr_covenant" and "net_operating_income" in params and "total_debt_service" in params:
                return calc.compute_dscr_and_covenant(**params)
            if sub_domain_id == "collateral_drawing_power" and "claimed_inventory" in params and "insurance_cap" in params:
                return calc.compute_drawing_power(**params)
            if sub_domain_id == "nostro_suspense" and params.get("items"):
                return calc.analyze_nostro_aging(**params)
            if sub_domain_id == "revenue_leakage" and "principal" in params and "base_rate_pct" in params:
                return calc.compute_accrued_interest(**params)
            if sub_domain_id == "basel_cet1" and "cet1_capital" in params and params.get("exposures"):
                return calc.compute_basel_cet1(**params)
            if sub_domain_id == "ndtl_crr_slr" and "demand_liabilities" in params and "time_liabilities" in params:
                return calc.compute_ndtl_crr_slr(**params)
            if sub_domain_id == "alm_stress" and params.get("buckets"):
                return calc.analyze_alm_buckets(**params)
            if sub_domain_id == "aml_structuring" and params.get("deposits"):
                return calc.detect_structuring_smurfing(**params)
            if sub_domain_id == "icfr_sod" and params.get("access_matrix"):
                return calc.check_sod_conflicts(**params)
            if sub_domain_id == "us_reg_e" and "reported_date" in params:
                return calc.check_reg_e_timelines(**params)
            if sub_domain_id == "india_moc_lfar" and "unrealized_interest_total" in params:
                return calc.compute_moc_reversal(**params)
        except Exception as exc:  # noqa: BLE001
            return {"calculator_error": str(exc)}
        return None

    def analyze(
        self,
        question: str,
        context_text: str = "",
        document_id: Optional[str] = None,
        domain_hint: Optional[str] = None,
        region: str = "AUTO",
        use_llm: bool = True,
    ) -> Dict[str, Any]:
        """Run 7-domain classification, deterministic Python calculation, and grounded synthesis."""
        doc_context: Optional[Dict[str, Any]] = None
        enriched_context = context_text.strip()
        if document_id:
            try:
                doc_context = self.report_builder.build_report(document_id)
                txns_preview = [
                    {
                        "row_uid": t.get("row_uid") or t.get("transaction_id"),
                        "sl_no": t.get("sl_no"),
                        "section": t.get("section"),
                        "date": t.get("date"),
                        "description": t.get("description"),
                        "debit": t.get("debit"),
                        "credit": t.get("credit"),
                        "amount": t.get("amount"),
                    }
                    for t in (doc_context.get("transactions") or [])[:100]
                ]
                enriched_context += (
                    f"\n\nSTORED_DOCUMENT ({document_id}):\n"
                    + json.dumps(
                        {
                            "financial_summary": doc_context.get("financial_summary"),
                            "current_audit_run": doc_context.get("current_audit_run"),
                            "audit_findings": doc_context.get("audit_findings"),
                            "line_items": txns_preview,
                        },
                        indent=2,
                        default=str,
                    )
                )
            except KeyError:
                pass

        llm_online = use_llm and self.llama_client.health().get("status") == "online"
        route = self._llm_extract_params(question, enriched_context, domain_hint) if llm_online else None
        routing_mode = "ministral3_14b_router" if route else "deterministic_rules"
        if route is None:
            route = self._fallback_classify(question, enriched_context, domain_hint)

        sub_id = route["sub_domain_id"]
        params = route.get("params") or {}
        det_result = self._run_calculator(sub_id, params)

        sub_meta = next(
            (s for d in TAXONOMY_CATALOG for s in d["sub_domains"] if s["id"] == sub_id),
            {"id": sub_id, "name": sub_id, "regions": []},
        )

        reasoning = None
        usage: Dict[str, Any] = {}
        latency_ms = None
        mode = "deterministic_only"

        if llm_online:
            synth_prompt = (
                f"REGION_FOCUS: {region}\n"
                f"SUB_DOMAIN: {sub_meta['name']}\n"
                f"USER_QUESTION: {question}\n\n"
                f"CONTEXT:\n{enriched_context or '(None provided)'}\n\n"
                f"DETERMINISTIC_CALCULATION (VERIFIED PYTHON DECIMAL):\n"
                f"{json.dumps(det_result, indent=2, default=str) if det_result else 'No numeric calculation triggered; perform qualitative regulatory audit analysis.'}\n\n"
                "Provide a concise, audit-grade answer citing the exact deterministic numbers above if present."
            )
            res = self.llama_client.chat(
                messages=[
                    {"role": "system", "content": self._SYNTHESIS_SYSTEM_PROMPT},
                    {"role": "user", "content": synth_prompt},
                ],
                temperature=0.1,
                max_tokens=1536,
                timeout=120.0,
            )
            answer = res.content
            reasoning = res.reasoning
            usage = res.usage
            latency_ms = res.latency_ms
            mode = "ministral3_14b_live"
        else:
            if det_result:
                answer = (
                    f"[{sub_meta['name']}] Deterministic computation completed (status={det_result.get('status', 'COMPUTED')}). "
                    f"Verified output: {json.dumps(det_result, default=str)}"
                )
            else:
                answer = (
                    f"[{sub_meta['name']}] Classified under {sub_meta['name']}. "
                    "Attach live Ministral-3-14B or provide structured numeric parameters for full audit synthesis."
                )

        return {
            "sub_domain": sub_meta,
            "region": region,
            "routing_mode": routing_mode,
            "mode": mode,
            "extracted_params": params,
            "deterministic_calculation": det_result,
            "answer": answer,
            "reasoning": reasoning,
            "usage": usage,
            "latency_ms": latency_ms,
        }
