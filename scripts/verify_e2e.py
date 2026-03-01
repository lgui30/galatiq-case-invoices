#!/usr/bin/env python3
"""
End-to-end verification script for all 16 invoices.

Runs each invoice through the full pipeline and verifies expected outcomes.
Resets the processed_invoices table before running to ensure a clean, repeatable state.

Usage (from project root):
    python scripts/verify_e2e.py
"""
from __future__ import annotations

import sqlite3
import sys
from pathlib import Path
from typing import Optional

# Make project root importable regardless of where the script is invoked from
_PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(_PROJECT_ROOT / ".env")

from src.db.setup import DB_PATH, setup_database  # noqa: E402
from main import process_invoice  # noqa: E402

# ---------------------------------------------------------------------------
# Expected outcomes
# (status, rejection_stage) — rejection_stage=None means either not applicable
# or flexible (e.g. ingestion vs validation both acceptable for INV-1009)
# ---------------------------------------------------------------------------

# Ordered list so INV-1004.json is always processed before INV-1004_revised.json
# (required for duplicate-detection to fire on the revised version)
EXPECTED: list[tuple[str, str, Optional[str]]] = [
    # (filename, expected_status, expected_rejection_stage or None)
    ("invoice_1001.txt",          "approved",  None),
    ("invoice_1002.txt",          "rejected",  "validation"),
    ("invoice_1003.txt",          "rejected",  "approval"),
    ("invoice_1004.json",         "approved",  None),
    ("invoice_1004_revised.json", "approved",  None),   # duplicate WARNING but still approved
    ("invoice_1005.json",         "rejected",  "validation"),
    ("invoice_1006.csv",          "approved",  None),
    ("invoice_1007.csv",          "rejected",  "validation"),
    ("invoice_1008.txt",          "rejected",  "validation"),
    ("invoice_1009.json",         "rejected",  None),   # ingestion OR validation – both ok
    ("invoice_1010.txt",          "approved",  None),
    ("invoice_1011.txt",          "approved",  None),
    ("invoice_1012.txt",          "approved",  None),
    ("invoice_1013.json",         "rejected",  "validation"),
    ("invoice_1014.xml",          "rejected",  "approval"),
    ("invoice_1015.csv",          "approved",  None),
    ("invoice_1016.json",         "rejected",  "validation"),
]

_GREEN = "\033[32m"
_RED = "\033[31m"
_YELLOW = "\033[33m"
_BOLD = "\033[1m"
_RESET = "\033[0m"


def _c(text: str, *codes: str) -> str:
    return "".join(codes) + text + _RESET


def reset_processed_invoices() -> None:
    """Delete all rows from processed_invoices so duplicate detection starts fresh."""
    try:
        conn = sqlite3.connect(str(DB_PATH))
        conn.execute("DELETE FROM processed_invoices")
        conn.commit()
        conn.close()
        print("  Cleared processed_invoices table for clean run.")
    except sqlite3.OperationalError:
        # Table may not exist yet — setup_database() will create it on first use
        pass


def main() -> int:
    print(_c("=" * 64, _BOLD))
    print(_c("  Acme Corp Invoice Pipeline — End-to-End Verification", _BOLD))
    print(_c("=" * 64, _BOLD))
    print()

    # Initialise DB (idempotent) and clear stale processed-invoice records
    setup_database()
    reset_processed_invoices()
    print()

    invoices_dir = _PROJECT_ROOT / "data" / "invoices"
    results: list[dict] = []
    passed = 0
    failed = 0
    errors = 0

    for filename, exp_status, exp_stage in EXPECTED:
        path = invoices_dir / filename
        if not path.exists():
            print(f"  {_c('SKIP', _YELLOW)} {filename} — file not found")
            continue

        try:
            state = process_invoice(str(path))
        except Exception as exc:
            errors += 1
            failed += 1
            print(f"  {_c('ERROR', _RED)} {filename} — {exc}")
            results.append({"file": filename, "ok": False, "note": f"exception: {exc}"})
            continue

        actual_status = state.get("status", "unknown")
        payment = state.get("payment_result")
        actual_stage: Optional[str] = payment.rejection_stage if payment else None

        # Determine pass/fail
        status_ok = actual_status == exp_status
        if exp_stage is None:
            # We don't care about the rejection stage — just the final status
            stage_ok = True
        else:
            stage_ok = actual_stage == exp_stage

        ok = status_ok and stage_ok

        if ok:
            passed += 1
            stage_info = f" at {actual_stage}" if actual_stage else ""
            print(
                f"  {_c('PASS', _GREEN)} {filename}: "
                f"{_c(actual_status.upper(), _BOLD)}{stage_info}"
            )
        else:
            failed += 1
            exp_desc = exp_status + (f" at {exp_stage}" if exp_stage else "")
            got_desc = actual_status + (f" at {actual_stage}" if actual_stage else "")
            print(
                f"  {_c('FAIL', _RED)} {filename}: "
                f"expected {_c(exp_desc, _BOLD)}, got {_c(got_desc, _BOLD)}"
            )
            # Print relevant flags for debugging
            vr = state.get("validation_result")
            if vr and vr.flags:
                for flag in vr.flags:
                    print(f"         flag [{flag.severity.value}] {flag.message}")
            ar = state.get("approval_result")
            if ar:
                print(f"         approval decision: {ar.decision}")

        results.append({"file": filename, "ok": ok, "expected": exp_status, "actual": actual_status})

    # Summary
    total = len(EXPECTED)
    print()
    print(_c("=" * 64, _BOLD))
    print(_c("  Results Summary", _BOLD))
    print(_c("=" * 64, _BOLD))
    approved_count = sum(1 for r in results if r.get("actual") == "approved")
    rejected_count = sum(1 for r in results if r.get("actual") == "rejected")
    print(f"  Processed: {len(results)} / {total} invoices")
    print(f"  Approved:  {approved_count}")
    print(f"  Rejected:  {rejected_count}")
    print(f"  Errors:    {errors}")
    print()
    if failed == 0:
        print(_c(f"  ALL {passed} TESTS PASSED", _BOLD, _GREEN))
    else:
        print(_c(f"  {passed} passed, {failed} failed", _BOLD, _RED))
    print()

    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
