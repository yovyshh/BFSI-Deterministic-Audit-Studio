"""FastAPI Web UI & API server for the BFSI Deterministic Audit Engine."""

from .server import app, create_app

__all__ = ["app", "create_app"]
