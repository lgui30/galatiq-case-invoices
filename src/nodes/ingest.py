"""
ingest node — dispatches to the right parser and performs self-correction.

Parser dispatch:
  json  → parse_json
  csv   → parse_csv
  xml   → parse_xml
  txt / pdf → parse_text_with_llm

Self-correction (LLM-based formats only):
  After a first failed attempt that still has missing critical fields, the
  second call prepends a correction hint to the raw content so the LLM can
  focus on what was missed.  After 2 attempts with still-missing fields,
  status is set to 'error'.

Deterministic parsers (JSON/CSV/XML) set error immediately on missing fields
because repeating the same deterministic parse would produce the same result.
"""
from __future__ import annotations

import os
from typing import Any, Optional

from src.models import InvoiceData
from src.state import InvoiceState
from src.tools.llm import get_llm
from src.tools.logger import get_logger
from src.tools.parsers import parse_csv, parse_json, parse_text_with_llm, parse_xml

_log = get_logger("ingest")


def _missing_critical_fields(invoice: InvoiceData) -> list[str]:
    """Return names of any missing critical fields.

    Only checks invoice_number and line_items — the minimum needed for
    validation to proceed.  An empty vendor is a business-rule violation
    caught by the validate node (HARD_FAIL), not a parsing failure.
    """
    missing: list[str] = []
    if not invoice.invoice_number:
        missing.append("invoice_number")
    if not invoice.line_items:
        missing.append("line_items")
    return missing


def ingest(state: InvoiceState) -> dict[str, Any]:
    """Parse the invoice content and populate state['invoice'].

    Args:
        state: InvoiceState with raw_content and file_format set.

    Returns:
        Partial state dict updating invoice, ingestion_attempts,
        ingestion_issues, and audit_log. Sets status='error' if parsing
        fails or critical fields are still missing after max attempts.
    """
    file_format: str = state.get("file_format") or "txt"
    raw_content: str = state.get("raw_content") or ""
    attempts: int = state.get("ingestion_attempts") or 0
    prior_issues: list[str] = list(state.get("ingestion_issues") or [])
    audit_log: list[str] = list(state.get("audit_log") or [])
    file_path: str = state.get("file_path") or ""

    invoice: Optional[InvoiceData] = None
    parse_error: Optional[str] = None

    try:
        if file_format == "json":
            invoice = parse_json(raw_content)
        elif file_format == "csv":
            invoice = parse_csv(raw_content)
        elif file_format == "xml":
            invoice = parse_xml(raw_content)
        else:
            # txt or pdf — LLM-based parsing
            llm = get_llm()
            content = raw_content
            if attempts > 0 and prior_issues:
                # Prepend self-correction hint so the LLM focuses on what was missed
                hint = (
                    f"[Note: A previous extraction attempt failed to extract these fields: "
                    f"{', '.join(prior_issues)}. "
                    f"Look more carefully at the text and extract all available data.]\n\n"
                )
                content = hint + raw_content
            invoice = parse_text_with_llm(content, llm)
    except Exception as exc:
        parse_error = str(exc)

    base_name = os.path.basename(file_path) if file_path else "unknown"
    audit_log.append(
        f"Ingestion: Parsed {base_name} as {file_format.upper()} format"
    )

    if invoice is None:
        is_llm_format = file_format in ("txt", "pdf")
        can_retry = is_llm_format and attempts < 1

        if can_retry:
            # LLM parse exception on first attempt — allow retry with correction hint
            audit_log.append(
                f"Ingestion: LLM parse failed — {parse_error}. "
                f"Will retry with correction hint."
            )
            return {
                "invoice": None,
                "ingestion_attempts": attempts + 1,
                "ingestion_issues": [f"Parse error: {parse_error}"],
                "audit_log": audit_log,
            }

        # Deterministic format or max retries exhausted — terminal error
        audit_log.append(f"Ingestion: Parse failed — {parse_error}")
        return {
            "invoice": None,
            "ingestion_attempts": attempts + 1,
            "ingestion_issues": [f"Parse error: {parse_error}"],
            "status": "error",
            "audit_log": audit_log,
        }

    missing = _missing_critical_fields(invoice)

    if missing:
        audit_log.append(
            f"Ingestion: Missing critical fields: {', '.join(missing)}"
        )
        is_deterministic = file_format in ("json", "csv", "xml")
        at_max_attempts = attempts >= 1

        if is_deterministic or at_max_attempts:
            # Cannot improve by retrying: set error now
            return {
                "invoice": invoice,
                "ingestion_attempts": attempts + 1,
                "ingestion_issues": missing,
                "status": "error",
                "audit_log": audit_log,
            }

        # First LLM attempt — allow the graph to route back for a retry
        return {
            "invoice": invoice,
            "ingestion_attempts": attempts + 1,
            "ingestion_issues": missing,
            "audit_log": audit_log,
        }

    # Success
    _log.info(
        "Ingestion succeeded",
        extra={
            "stage": "ingest",
            "invoice_id": invoice.invoice_number,
            "vendor": invoice.vendor,
            "line_items": len(invoice.line_items),
            "total": invoice.total,
        },
    )
    audit_log.append(
        f"Ingestion: Extracted {invoice.invoice_number} from {invoice.vendor}, "
        f"{len(invoice.line_items)} line item(s), total ${invoice.total}"
    )
    return {
        "invoice": invoice,
        "ingestion_attempts": attempts + 1,
        "ingestion_issues": [],
        "ingestion_confidence": 1.0,
        "audit_log": audit_log,
    }
