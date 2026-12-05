"""
Configurable BFSI Audit Profiles.

Each profile selects mandatory deterministic rules. The LLM never decides
whether mandatory financial verification rules can be skipped.
"""

from __future__ import annotations

from typing import Dict, List

AUDIT_PROFILES: Dict[str, List[str]] = {
    "BANK_STATEMENT_INTEGRITY": [
        "QUAL-001",
        "BAL-001",
        "BAL-002",
        "BAL-003",
        "DUP-001",
        "MIS-001",
    ],
    "BANK_RECONCILIATION": [
        "QUAL-001",
        "BAL-002",
        "CMP-001",
        "MIS-001",
    ],
    "INVOICE_VERIFICATION": [
        "QUAL-001",
        "INV-001",
        "BAL-001",
        "BAL-002",
        "DUP-001",
        "CMP-001",
    ],
    "TRANSACTION_VALIDATION": [
        "QUAL-001",
        "BAL-001",
        "BAL-003",
        "DUP-001",
    ],
    "INCOME_EXPENDITURE_AUDIT": [
        "QUAL-001",
        "BAL-001",
        "BAL-002",
        "SUB-001",
        "CON-001",
        "DUP-001",
    ],
}


def get_profile_rules(profile_name: str) -> List[str]:
    key = profile_name.strip().upper()
    if key not in AUDIT_PROFILES:
        raise KeyError(
            f"Unknown audit profile '{profile_name}'. Available profiles: {sorted(AUDIT_PROFILES.keys())}"
        )
    return list(AUDIT_PROFILES[key])
