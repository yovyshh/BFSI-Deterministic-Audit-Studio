"""
Phase 3: Neuro-Symbolic Execution Layer — Read-Only SQLite SQL (Minor Units) + AST-Restricted PAL Sandbox.

  - Layer A: Read-only SQLite connection (`mode=ro`) with `sqlite3.set_authorizer`
    allowing ONLY SELECT over whitelisted audit tables (`transactions`, `documents`,
    `financial_summaries`, `audit_findings`, `audit_runs`, `query_params`),
    plus progress-handler timeout & row cap.
  - Layer B: AST-restricted pure-Python sandbox (PAL) operating on `Decimal`,
    `FinancialQuantity`, `PARAMS`, and `ROWS`, forbidding imports, dunders,
    while-loops, and side-effecting builtins.
"""

from __future__ import annotations

import ast
import sqlite3
import time
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set

from querying.policy_and_units import AuditPolicyContext, FinancialQuantity, UnitMismatchError

ALLOWED_SQL_TABLES: Set[str] = {
    "transactions",
    "documents",
    "document_versions",
    "financial_summaries",
    "audit_runs",
    "audit_findings",
}

ALLOWED_SQL_FUNCTIONS: Set[str] = {
    "sum", "count", "min", "max", "avg", "total", "coalesce", "ifnull", "nullif",
    "abs", "round", "cast", "lower", "upper", "trim", "ltrim", "rtrim", "instr",
    "substr", "substring", "length", "like", "glob", "iif", "date", "julianday",
    "strftime", "typeof", "replace",
}


class SandboxSecurityError(ValueError):
    """Raised when generated SQL or PAL code violates read-only sandbox rules."""


def _sql_authorizer(action: int, arg1: Optional[str], arg2: Optional[str], dbname: Optional[str], source: Optional[str]) -> int:
    if action == sqlite3.SQLITE_SELECT:
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_READ:
        if arg1 and arg1.lower() in ALLOWED_SQL_TABLES:
            return sqlite3.SQLITE_OK
        return sqlite3.SQLITE_DENY
    if action == sqlite3.SQLITE_FUNCTION:
        if arg2 and arg2.lower() in ALLOWED_SQL_FUNCTIONS:
            return sqlite3.SQLITE_OK
        return sqlite3.SQLITE_DENY
    return sqlite3.SQLITE_DENY


def validate_sql_text(sql: str) -> str:
    """Pre-flight check ensuring SQL is a single SELECT/WITH query with no mutating keywords."""
    cleaned = (sql or "").strip().rstrip(";").strip()
    if not cleaned:
        raise SandboxSecurityError("Empty SQL query.")
    if ";" in cleaned:
        raise SandboxSecurityError("Multiple SQL statements are forbidden.")
    low = cleaned.lower()
    if not (low.startswith("select ") or low.startswith("with ")):
        raise SandboxSecurityError("Only SELECT / WITH CTE read-only queries are allowed.")
    forbidden = ("insert ", "update ", "delete ", "drop ", "alter ", "attach ", "detach ", "pragma ", "create ", "replace ", "vacuum", "sqlite_master", "sqlite_schema")
    if any(tok in low for tok in forbidden):
        raise SandboxSecurityError("Forbidden SQL keyword or schema table referenced.")
    return cleaned


def execute_readonly_sql(
    db_path: Path | str,
    sql: str,
    params: Optional[Sequence[Any] | Dict[str, Any]] = None,
    max_rows: int = 200,
    timeout_s: float = 2.0,
) -> List[Dict[str, Any]]:
    """Execute a validated read-only SQL query against SQLite with `set_authorizer` & timeout."""
    cleaned_sql = validate_sql_text(sql)
    uri = f"file:{Path(db_path).resolve()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    conn.row_factory = sqlite3.Row
    deadline = time.monotonic() + timeout_s

    def _progress() -> int:
        return 1 if time.monotonic() > deadline else 0

    try:
        conn.set_progress_handler(_progress, 5000)
        conn.set_authorizer(_sql_authorizer)
        cur = conn.execute(cleaned_sql, params or ())
        rows = cur.fetchmany(max_rows)
        return [dict(r) for r in rows]
    except sqlite3.DatabaseError as exc:
        raise SandboxSecurityError(f"Read-only SQL execution blocked or failed: {exc}") from exc
    finally:
        conn.close()


def minor_to_decimal(minor_val: Optional[int], currency: str = "INR") -> Optional[Decimal]:
    if minor_val is None:
        return None
    scale = 0 if (currency or "").upper() == "JPY" else 2
    return (Decimal(int(minor_val)) / (Decimal(10) ** scale)).quantize(
        Decimal("1") if scale == 0 else Decimal("0.01"),
        rounding=ROUND_HALF_UP,
    )


# ---------------------------------------------------------------------------
# Layer B: AST-Restricted Python Sandbox (PAL)
# ---------------------------------------------------------------------------

_ALLOWED_AST_NODES = (
    ast.Module,
    ast.Assign,
    ast.AugAssign,
    ast.AnnAssign,
    ast.Expr,
    ast.If,
    ast.For,
    ast.Break,
    ast.Continue,
    ast.Pass,
    ast.Name,
    ast.Load,
    ast.Store,
    ast.Constant,
    ast.List,
    ast.Tuple,
    ast.Dict,
    ast.Set,
    ast.ListComp,
    ast.SetComp,
    ast.DictComp,
    ast.GeneratorExp,
    ast.comprehension,
    ast.BinOp,
    ast.UnaryOp,
    ast.BoolOp,
    ast.Compare,
    ast.IfExp,
    ast.Subscript,
    ast.Slice,
    ast.Call,
    ast.Attribute,
    ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod,
    ast.UAdd, ast.USub, ast.Not,
    ast.And, ast.Or,
    ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.In, ast.NotIn, ast.Is, ast.IsNot,
)

_ALLOWED_ATTRS: Set[str] = {
    "get", "items", "keys", "values", "append", "lower", "upper", "strip",
    "startswith", "endswith", "quantize", "value", "currency", "scale_exp", "kind",
    "add", "subtract", "rescale",
}

_SAFE_BUILTINS: Dict[str, Any] = {
    "Decimal": Decimal,
    "FinancialQuantity": FinancialQuantity,
    "UnitMismatchError": UnitMismatchError,
    "ROUND_HALF_UP": ROUND_HALF_UP,
    "min": min,
    "max": max,
    "sum": sum,
    "len": len,
    "abs": abs,
    "round": round,
    "sorted": sorted,
    "any": any,
    "all": all,
    "int": int,
    "str": str,
    "bool": bool,
    "list": list,
    "dict": dict,
    "set": set,
    "range": range,
    "enumerate": enumerate,
    "True": True,
    "False": False,
    "None": None,
}


def validate_pal_ast(code: str) -> ast.Module:
    """Validate Python PAL snippet strictly against the AST whitelist."""
    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as exc:
        raise SandboxSecurityError(f"PAL syntax error: {exc}") from exc

    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED_AST_NODES):
            raise SandboxSecurityError(f"Forbidden AST construct in PAL code: {type(node).__name__}")
        if isinstance(node, ast.Name) and node.id.startswith("_"):
            raise SandboxSecurityError(f"Forbidden private/dunder identifier: {node.id}")
        if isinstance(node, ast.Attribute):
            if node.attr.startswith("_") or node.attr not in _ALLOWED_ATTRS:
                raise SandboxSecurityError(f"Forbidden attribute access in PAL code: .{node.attr}")
        if isinstance(node, ast.Constant) and isinstance(node.value, float):
            raise SandboxSecurityError("Binary float literals are forbidden in PAL; use Decimal('...').")
    return tree


def execute_pal_code(
    code: str,
    rows: Optional[List[Dict[str, Any]]] = None,
    policy_ctx: Optional[AuditPolicyContext] = None,
    extra_vars: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Execute AST-validated pure-Decimal PAL code over read-only rows & PARAMS.
    Code must assign its final answer to `result` (or `output`).
    """
    tree = validate_pal_ast(code)
    params_dec = policy_ctx.to_params_dict() if policy_ctx else {}
    params_qty = policy_ctx.to_quantities_dict() if policy_ctx else {}
    safe_rows = [dict(r) for r in (rows or [])]
    if len(safe_rows) > 5000:
        raise SandboxSecurityError("PAL row limit (5000) exceeded.")

    env: Dict[str, Any] = {
        "__builtins__": {},
        **_SAFE_BUILTINS,
        "ROWS": safe_rows,
        "PARAMS": params_dec,
        "PARAM_QUANTITIES": params_qty,
        "STEPS": {},
    }
    if extra_vars:
        env.update(extra_vars)

    exec(compile(tree, filename="<pal_sandbox>", mode="exec"), env, env)  # noqa: S102
    res_val = env.get("result", env.get("output"))
    return {
        "result": res_val,
        "locals": {
            k: v for k, v in env.items()
            if k not in _SAFE_BUILTINS and k not in {"__builtins__", "ROWS", "PARAMS", "PARAM_QUANTITIES", "STEPS", *(extra_vars or {}).keys()}
        },
    }
