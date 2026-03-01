#!/usr/bin/env python3
"""
CLI entry point for the Acme Corp Invoice Processing pipeline.

Usage:
    python main.py --invoice_path=data/invoices/invoice_1001.txt
    python main.py --invoice_path=data/invoices/invoice_1001.txt --format=json
    python main.py --batch=data/invoices/
    python main.py --batch=data/invoices/ --format=json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

load_dotenv()

from src.db.setup import reset_processed_invoices, setup_database
from src.graph import build_graph
from src.state import InvoiceState

# ---------------------------------------------------------------------------
# ANSI colour helpers (no external dependency)
# ---------------------------------------------------------------------------

_GREEN = "\033[32m"
_RED = "\033[31m"
_YELLOW = "\033[33m"
_CYAN = "\033[36m"
_BOLD = "\033[1m"
_RESET = "\033[0m"


def _colour(text: str, *codes: str) -> str:
    """Wrap text in ANSI colour codes."""
    return "".join(codes) + text + _RESET


# ---------------------------------------------------------------------------
# Pipeline invocation
# ---------------------------------------------------------------------------


def process_invoice(file_path: str) -> InvoiceState:
    """Run a single invoice through the full pipeline and return final state."""
    graph = build_graph()
    initial_state: InvoiceState = {
        "file_path": file_path,
        "audit_log": [],
        "ingestion_attempts": 0,
        "ingestion_issues": [],
        "status": "pending",
    }
    result = graph.invoke(initial_state)
    return result  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# Output formatters
# ---------------------------------------------------------------------------


def _state_to_dict(state: InvoiceState) -> dict[str, Any]:
    """Serialize InvoiceState to a plain dict (handles Pydantic models)."""
    out: dict[str, Any] = {}
    for key, value in state.items():
        if hasattr(value, "model_dump"):
            out[key] = value.model_dump()
        elif isinstance(value, list) and value and hasattr(value[0], "model_dump"):
            out[key] = [v.model_dump() if hasattr(v, "model_dump") else v for v in value]
        else:
            out[key] = value
    return out


def format_json(state: InvoiceState) -> str:
    """Return JSON-formatted output of the full state."""
    return json.dumps(_state_to_dict(state), indent=2, default=str)


def format_human(state: InvoiceState, file_path: str) -> str:
    """Return human-readable summary of the invoice processing result."""
    lines: list[str] = []

    invoice = state.get("invoice")
    payment = state.get("payment_result")
    validation = state.get("validation_result")
    approval = state.get("approval_result")
    status = state.get("status", "unknown")

    # Header
    invoice_id = invoice.invoice_number if invoice else Path(file_path).stem
    vendor = invoice.vendor if invoice else "Unknown"
    amount = invoice.total if invoice else 0.0
    currency = invoice.currency if invoice else "USD"

    lines.append(_colour("=" * 60, _BOLD))
    lines.append(_colour(f"  Invoice: {invoice_id}", _BOLD))
    lines.append(f"  Vendor:  {vendor}")
    lines.append(f"  Amount:  {currency} {amount:,.2f}")

    # Status badge
    if status == "approved":
        badge = _colour("APPROVED", _BOLD, _GREEN)
    elif status == "rejected":
        badge = _colour("REJECTED", _BOLD, _RED)
    else:
        badge = _colour(status.upper(), _BOLD, _YELLOW)
    lines.append(f"  Status:  {badge}")
    lines.append(_colour("=" * 60, _BOLD))

    # Flags
    if validation and validation.flags:
        lines.append("")
        lines.append(_colour("Flags:", _BOLD))
        for flag in validation.flags:
            if flag.severity.value == "HARD_FAIL":
                sev_colour = _RED
            elif flag.severity.value == "WARNING":
                sev_colour = _YELLOW
            else:
                sev_colour = _CYAN
            sev_label = _colour(f"[{flag.severity.value}]", sev_colour)
            lines.append(f"  {sev_label} {flag.message}")

    # Payment / rejection details
    if payment:
        lines.append("")
        if payment.status == "paid":
            lines.append(
                _colour(
                    f"Payment: Paid {currency} {payment.amount:,.2f} to {payment.vendor}",
                    _GREEN,
                )
            )
        elif payment.status == "rejected":
            stage = payment.rejection_stage or "unknown"
            reason = payment.rejection_reason or "No reason provided"
            lines.append(_colour(f"Rejected at [{stage}]: {reason}", _RED))

    # Key reasoning from approval
    if approval and not approval.auto_rejected and approval.final_reasoning:
        lines.append("")
        lines.append(_colour("Key Reasoning:", _BOLD))
        reasoning = approval.final_reasoning
        if len(reasoning) > 300:
            reasoning = reasoning[:297] + "..."
        lines.append(f"  {reasoning}")
    elif approval and approval.auto_rejected:
        lines.append("")
        lines.append(_colour("Auto-rejected: fraud heuristics triggered", _RED))

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Batch processing
# ---------------------------------------------------------------------------

SUPPORTED_EXTENSIONS = {".txt", ".json", ".csv", ".xml", ".pdf"}


def collect_invoice_files(directory: str) -> list[Path]:
    """Return all supported invoice files in the directory, sorted by name."""
    d = Path(directory)
    files: list[Path] = []
    for ext in SUPPORTED_EXTENSIONS:
        files.extend(d.glob(f"*{ext}"))
    return sorted(files)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> int:
    """CLI entry point. Returns exit code (0=success, 1=error)."""
    parser = argparse.ArgumentParser(
        prog="main.py",
        description="Acme Corp Invoice Processing Pipeline",
    )
    parser.add_argument(
        "--invoice_path",
        metavar="FILE",
        help="Path to a single invoice file to process",
    )
    parser.add_argument(
        "--batch",
        metavar="DIR",
        help="Directory of invoice files to process in batch",
    )
    parser.add_argument(
        "--format",
        choices=["human", "json"],
        default="human",
        help="Output format: human (default) or json",
    )
    parser.add_argument(
        "--reset-duplicates",
        action="store_true",
        default=False,
        help="Clear duplicate-invoice tracking before processing (for demos/tests)",
    )

    args = parser.parse_args()

    if not args.invoice_path and not args.batch:
        parser.print_help()
        return 1

    # Initialise the database on startup (idempotent).
    setup_database()

    # Only reset duplicate tracking when explicitly requested.
    if args.reset_duplicates:
        reset_processed_invoices()

    use_json = args.format == "json"

    if args.invoice_path:
        # ---- Single invoice mode ----
        file_path = args.invoice_path
        if not Path(file_path).exists():
            print(f"Error: file not found: {file_path}", file=sys.stderr)
            return 1
        try:
            state = process_invoice(file_path)
        except Exception as exc:
            print(f"Error processing {file_path}: {exc}", file=sys.stderr)
            return 1

        if use_json:
            print(format_json(state))
        else:
            print(format_human(state, file_path))
        return 0

    # ---- Batch mode ----
    files = collect_invoice_files(args.batch)
    if not files:
        print(f"No supported invoice files found in: {args.batch}", file=sys.stderr)
        return 1

    batch_results: list[dict[str, Any]] = []
    errors = 0

    for f in files:
        try:
            state = process_invoice(str(f))
        except Exception as exc:
            print(f"Error processing {f.name}: {exc}", file=sys.stderr)
            errors += 1
            continue

        if use_json:
            batch_results.append({"file": str(f), "result": _state_to_dict(state)})
        else:
            print(format_human(state, str(f)))
            print()  # blank line between invoices

    if use_json and batch_results:
        print(json.dumps(batch_results, indent=2, default=str))

    return 0 if errors == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
