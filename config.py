"""
Configuration for the BFSI Compute-First Financial Intelligence & Audit Engine.

All filesystem paths are relative to PROJECT_ROOT using pathlib.
All monetary precision and tolerance settings use Python Decimal (never float).
"""

from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Dict

ENGINE_NAME: str = "BFSI Compute-First Financial Intelligence & Audit Engine"
ENGINE_VERSION: str = "1.0.0"

# Relative directory layout
PROJECT_ROOT: Path = Path(__file__).resolve().parent
DATA_DIR: Path = PROJECT_ROOT / "data"
SAMPLES_DIR: Path = PROJECT_ROOT / "samples"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"
DOCS_DIR: Path = PROJECT_ROOT / "docs"
DEFAULT_DB_PATH: Path = DATA_DIR / "financial_knowledge.db"

# Currency precision and rounding policy
ROUNDING_POLICY: str = ROUND_HALF_UP
CURRENCY_PRECISION: Dict[str, int] = {
    "INR": 2,
    "USD": 2,
    "EUR": 2,
    "GBP": 2,
    "AED": 2,
    "SGD": 2,
    "JPY": 0,
}
DEFAULT_CURRENCY_DECIMALS: int = 2
ZERO_DECIMAL: Decimal = Decimal("0.00")
DEFAULT_VARIANCE_TOLERANCE: Decimal = Decimal("0.00")

# Extraction reliability threshold (probability metadata, never used in money math)
DEFAULT_MIN_EXTRACTION_CONFIDENCE: float = 0.85

# Strict calendar date format
ACCEPTED_DATE_FORMATS: tuple[str, ...] = ("%Y-%m-%d",)
