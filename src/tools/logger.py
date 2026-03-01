"""
Structured application logging for the invoice processing pipeline.

Emits structured logs (event, stage, invoice_id, status, latency_ms) while
preserving the audit_log list for business-level tracing in the UI.

Usage in nodes:
    from src.tools.logger import get_logger
    logger = get_logger(__name__)
    logger.info("event description", extra={"stage": "ingest", "invoice_id": "INV-1001"})
"""
from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone


_STANDARD_LOG_ATTRS = {
    "name",
    "msg",
    "args",
    "levelname",
    "levelno",
    "pathname",
    "filename",
    "module",
    "exc_info",
    "exc_text",
    "stack_info",
    "lineno",
    "funcName",
    "created",
    "msecs",
    "relativeCreated",
    "thread",
    "threadName",
    "processName",
    "process",
    "message",
    "asctime",
}


_CONFIGURED = False


class _JsonFormatter(logging.Formatter):
    """Render log records as JSON for machine-readable observability."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, object] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "event": record.getMessage(),
        }

        extras = {
            key: value
            for key, value in record.__dict__.items()
            if key not in _STANDARD_LOG_ATTRS
        }
        if extras:
            payload.update(extras)

        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)

        return json.dumps(payload, default=str)


def get_logger(name: str) -> logging.Logger:
    """Return a logger with the standard pipeline configuration.

    On first call, configures the root 'invoice_pipeline' logger with a
    structured format. Subsequent calls return child loggers.
    """
    global _CONFIGURED
    if not _CONFIGURED:
        _configure_root()
        _CONFIGURED = True
    return logging.getLogger(f"invoice_pipeline.{name}")


def _configure_root() -> None:
    """Set up the root invoice_pipeline logger with structured formatting."""
    root = logging.getLogger("invoice_pipeline")
    if root.handlers:
        return  # already configured (e.g. in tests)

    root.setLevel(logging.INFO)

    handler = logging.StreamHandler(sys.stderr)
    handler.setLevel(logging.INFO)

    handler.setFormatter(_JsonFormatter())
    root.addHandler(handler)
