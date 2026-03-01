"""
Integration tests — run every invoice through the full pipeline and assert
the expected outcome matches the prd-design.json test matrix.

These tests hit the real pipeline (including the LLM for text invoices) so they
are slower. Mark them with @pytest.mark.integration so `pytest -m "not integration"`
can skip them in CI.

For unit-test speed, we mock the LLM where needed (text invoices).
"""
from __future__ import annotations

import os
import shutil
import sqlite3
import tempfile
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from src.db.setup import DB_PATH, reset_processed_invoices, setup_database
from src.graph import build_graph
from src.state import InvoiceState

DATA_DIR = Path(__file__).parent.parent / "data" / "invoices"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _run_invoice(file_path: str) -> InvoiceState:
    """Run a single invoice through the full graph."""
    graph = build_graph()
    initial: InvoiceState = {
        "file_path": file_path,
        "audit_log": [],
        "ingestion_attempts": 0,
        "ingestion_issues": [],
        "status": "pending",
    }
    return graph.invoke(initial)  # type: ignore[return-value]


def _mock_llm_for_text(invoice_file: str) -> MagicMock:
    """Return a mock LLM that returns appropriate JSON for known text invoices."""
    responses = {
        "invoice_1001.txt": '{"invoice_number": "INV-1001", "vendor": "Widgets Inc.", "date": "2026-01-15", "due_date": "2026-02-01", "line_items": [{"item_name": "WidgetA", "quantity": 10, "unit_price": 250.00}, {"item_name": "WidgetB", "quantity": 5, "unit_price": 500.00}], "subtotal": 5000.00, "tax_rate": 0.0, "tax_amount": 0.0, "total": 5000.00, "currency": "USD", "payment_terms": "Net 15"}',
        "invoice_1002.txt": '{"invoice_number": "INV-1002", "vendor": "Gadgets Co.", "date": "2026-01-30", "due_date": "2026-01-30", "line_items": [{"item_name": "GadgetX", "quantity": 20, "unit_price": 750.00}], "subtotal": 15000.00, "total": 15000.00, "currency": "USD", "payment_terms": "Net 30"}',
        "invoice_1003.txt": '{"invoice_number": "INV-1003", "vendor": "Fraudster LLC", "date": "2026-01-20", "due_date": null, "line_items": [{"item_name": "FakeItem", "quantity": 100, "unit_price": 1000.00}], "total": 100000.00, "currency": "USD", "payment_terms": "Immediate"}',
        "invoice_1008.txt": '{"invoice_number": "INV-1008", "vendor": "NoProd Industries", "date": "2026-01-10", "due_date": "2026-01-20", "line_items": [{"item_name": "SuperGizmo", "quantity": 12, "unit_price": 400.00}, {"item_name": "MegaSprocket", "quantity": 6, "unit_price": 850.00}], "total": 9900.00, "currency": "USD"}',
        "invoice_1010.txt": '{"invoice_number": "INV-1010", "vendor": "Consolidated Materials Group", "date": "2026-01-27", "due_date": "2026-02-26", "line_items": [{"item_name": "WidgetA", "quantity": 8, "unit_price": 250.00}, {"item_name": "WidgetB", "quantity": 4, "unit_price": 500.00}, {"item_name": "GadgetX", "quantity": 2, "unit_price": 750.00}, {"item_name": "WidgetA", "quantity": 4, "unit_price": 300.00}], "subtotal": 6700.00, "tax_rate": 0.05, "tax_amount": 335.00, "total": 7185.00, "currency": "USD", "payment_terms": "Net 30"}',
        "invoice_1011.txt": '{"invoice_number": "INV-1011", "vendor": "Summit Manufacturing Co.", "date": "2026-01-20", "due_date": "2026-02-20", "line_items": [{"item_name": "WidgetA", "quantity": 6, "unit_price": 250.00}, {"item_name": "WidgetB", "quantity": 3, "unit_price": 500.00}], "subtotal": 3000.00, "tax_rate": 0.0, "tax_amount": 0.0, "total": 3000.00, "currency": "USD", "payment_terms": "Net 30"}',
        "invoice_1012.txt": '{"invoice_number": "INV-1012", "vendor": "QuickShip Distributers", "date": "2026-01-26", "due_date": "2026-02-25", "line_items": [{"item_name": "WidgetA", "quantity": 12, "unit_price": 250.00}, {"item_name": "WidgetB", "quantity": 7, "unit_price": 500.00}, {"item_name": "GadgetX", "quantity": 4, "unit_price": 750.00}], "subtotal": 9500.00, "tax_rate": 0.05, "tax_amount": 475.00, "total": 9975.00, "currency": "USD", "payment_terms": "Net 30"}',
    }

    mock = MagicMock()
    filename = Path(invoice_file).name

    if filename in responses:
        mock_resp = MagicMock()
        mock_resp.content = responses[filename]
        # For text invoices, get_llm() is called for both parsing AND approval.
        # The approval node uses 3 LLM calls (prosecute/defend/judge).
        # We return the JSON for parse, then generic approval responses.
        parse_response = MagicMock()
        parse_response.content = responses[filename]

        approve_response = MagicMock()
        approve_response.content = '{"decision": "APPROVE", "reasoning": "This invoice looks legitimate.", "confidence": 0.9}'

        mock.invoke.side_effect = [
            parse_response,  # parse_text_with_llm
            approve_response,  # prosecution
            approve_response,  # defense
            approve_response,  # judge
        ]
    return mock


# ---------------------------------------------------------------------------
# Expected outcomes (from prd-design.json)
# ---------------------------------------------------------------------------

EXPECTED = [
    # (filename, expected_status, rejection_stage_or_None)
    ("invoice_1001.txt", "approved", None),
    ("invoice_1002.txt", "rejected", "validation"),
    ("invoice_1003.txt", "rejected", "approval"),
    ("invoice_1004.json", "approved", None),
    ("invoice_1004_revised.json", "approved", None),
    ("invoice_1005.json", "rejected", "validation"),
    ("invoice_1006.csv", "approved", None),
    ("invoice_1007.csv", "rejected", "validation"),
    ("invoice_1008.txt", "rejected", "validation"),
    ("invoice_1009.json", "rejected", "validation"),
    ("invoice_1010.txt", "approved", None),
    ("invoice_1011.txt", "approved", None),
    ("invoice_1012.txt", "approved", None),
    ("invoice_1013.json", "rejected", "validation"),
    ("invoice_1014.xml", "rejected", "approval"),
    ("invoice_1015.csv", "approved", None),
    ("invoice_1016.json", "rejected", "validation"),
]

# Split into deterministic (no LLM needed) and LLM-dependent
DETERMINISTIC = [
    e for e in EXPECTED
    if e[0].endswith((".json", ".csv", ".xml"))
]

LLM_DEPENDENT = [
    e for e in EXPECTED
    if e[0].endswith(".txt")
]


# ---------------------------------------------------------------------------
# Deterministic tests (JSON/CSV/XML — no LLM mocking needed for parse)
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def fresh_db(tmp_path: Path):
    """Use a fresh SQLite DB for each test to avoid cross-test pollution."""
    db_file = tmp_path / "test_inventory.db"
    setup_database(db_file)

    with patch("src.tools.inventory.DB_PATH", db_file), \
         patch("src.nodes.validate.DB_PATH", db_file):
        yield db_file


@pytest.mark.parametrize("filename,expected_status,expected_stage", DETERMINISTIC)
def test_deterministic_invoices(
    filename: str,
    expected_status: str,
    expected_stage: str,
    fresh_db: Path,
) -> None:
    """Deterministic (JSON/CSV/XML) invoices produce the correct outcome."""
    file_path = str(DATA_DIR / filename)
    assert Path(file_path).exists(), f"Test file not found: {file_path}"

    # For invoices that reach approval (passed validation), mock the LLM
    mock_llm = MagicMock()
    approve_resp = MagicMock()
    approve_resp.content = '{"decision": "APPROVE", "reasoning": "This invoice is legitimate.", "confidence": 0.9}'
    mock_llm.invoke.return_value = approve_resp

    with patch("src.nodes.approve.get_llm", return_value=mock_llm):
        state = _run_invoice(file_path)

    assert state.get("status") == expected_status, (
        f"{filename}: expected status={expected_status}, got {state.get('status')}"
    )

    if expected_stage is not None:
        pr = state.get("payment_result")
        assert pr is not None, f"{filename}: expected payment_result"
        assert pr.rejection_stage == expected_stage, (
            f"{filename}: expected rejection at {expected_stage}, "
            f"got {pr.rejection_stage}"
        )


@pytest.mark.parametrize("filename,expected_status,expected_stage", LLM_DEPENDENT)
def test_text_invoices_with_mock_llm(
    filename: str,
    expected_status: str,
    expected_stage: str,
    fresh_db: Path,
) -> None:
    """Text invoices produce the correct outcome with mocked LLM responses."""
    file_path = str(DATA_DIR / filename)
    assert Path(file_path).exists(), f"Test file not found: {file_path}"

    mock_llm = _mock_llm_for_text(filename)

    with patch("src.nodes.ingest.get_llm", return_value=mock_llm), \
         patch("src.nodes.approve.get_llm", return_value=mock_llm):
        state = _run_invoice(file_path)

    assert state.get("status") == expected_status, (
        f"{filename}: expected status={expected_status}, got {state.get('status')}. "
        f"Validation flags: {[f.message for f in state.get('validation_result', type('', (), {'flags': []})()).flags] if state.get('validation_result') else 'N/A'}"
    )

    if expected_stage is not None:
        pr = state.get("payment_result")
        assert pr is not None, f"{filename}: expected payment_result"
        assert pr.rejection_stage == expected_stage, (
            f"{filename}: expected rejection at {expected_stage}, "
            f"got {pr.rejection_stage}"
        )


# ---------------------------------------------------------------------------
# Specific edge case assertions
# ---------------------------------------------------------------------------


def test_inv_1003_auto_rejected(fresh_db: Path) -> None:
    """INV-1003 must be caught by fraud heuristics, not LLM."""
    mock_llm = _mock_llm_for_text("invoice_1003.txt")

    with patch("src.nodes.ingest.get_llm", return_value=mock_llm), \
         patch("src.nodes.approve.get_llm", return_value=mock_llm):
        state = _run_invoice(str(DATA_DIR / "invoice_1003.txt"))

    ar = state.get("approval_result")
    assert ar is not None
    assert ar.auto_rejected is True


def test_inv_1004_revised_flags_duplicate(fresh_db: Path) -> None:
    """Processing INV-1004 then INV-1004_revised should flag duplicate."""
    mock_llm = MagicMock()
    resp = MagicMock()
    resp.content = '{"decision": "APPROVE", "reasoning": "Legitimate invoice.", "confidence": 0.9}'
    mock_llm.invoke.return_value = resp

    with patch("src.nodes.approve.get_llm", return_value=mock_llm):
        # Process original first
        _run_invoice(str(DATA_DIR / "invoice_1004.json"))
        # Then the revised version
        state = _run_invoice(str(DATA_DIR / "invoice_1004_revised.json"))

    vr = state.get("validation_result")
    assert vr is not None
    dup_flags = [f for f in vr.flags if f.category == "duplicate_invoice"]
    assert len(dup_flags) == 1


def test_inv_1010_aggregate_quantities(fresh_db: Path) -> None:
    """INV-1010: two WidgetA lines (8+4=12) must be aggregated, within stock 15."""
    mock_llm = _mock_llm_for_text("invoice_1010.txt")

    with patch("src.nodes.ingest.get_llm", return_value=mock_llm), \
         patch("src.nodes.approve.get_llm", return_value=mock_llm):
        state = _run_invoice(str(DATA_DIR / "invoice_1010.txt"))

    vr = state.get("validation_result")
    assert vr is not None
    assert vr.aggregate_quantities.get("WidgetA") == 12.0
    assert vr.passed is True


def test_inv_1013_math_error_and_stock(fresh_db: Path) -> None:
    """INV-1013: has stock exceeded + $50 math error."""
    mock_llm = MagicMock()
    resp = MagicMock()
    resp.content = '{"decision": "APPROVE", "reasoning": "OK", "confidence": 0.9}'
    mock_llm.invoke.return_value = resp

    with patch("src.nodes.approve.get_llm", return_value=mock_llm):
        state = _run_invoice(str(DATA_DIR / "invoice_1013.json"))

    assert state.get("status") == "rejected"
    vr = state.get("validation_result")
    assert vr is not None
    assert not vr.passed

    # Stock exceeded
    stock_flags = [f for f in vr.flags if f.category == "stock_exceeded"]
    assert len(stock_flags) >= 1

    # Math error
    math_flags = [f for f in vr.flags if f.category == "arithmetic_mismatch"]
    assert len(math_flags) == 1
    assert vr.arithmetic_check is not None
    assert abs(vr.arithmetic_check.discrepancy - 50.0) < 0.01


def test_inv_1014_currency_mismatch(fresh_db: Path) -> None:
    """INV-1014: EUR currency should result in rejection."""
    mock_llm = MagicMock()
    resp = MagicMock()
    resp.content = '{"decision": "APPROVE", "reasoning": "Looks fine.", "confidence": 0.9}'  # LLM might approve, override rejects
    mock_llm.invoke.return_value = resp

    with patch("src.nodes.approve.get_llm", return_value=mock_llm):
        state = _run_invoice(str(DATA_DIR / "invoice_1014.xml"))

    assert state.get("status") == "rejected"
    vr = state.get("validation_result")
    currency_flags = [f for f in vr.flags if f.category == "currency_mismatch"]
    assert len(currency_flags) == 1


def test_inv_1016_unknown_item(fresh_db: Path) -> None:
    """INV-1016: WidgetC not in inventory → HARD_FAIL."""
    mock_llm = MagicMock()
    resp = MagicMock()
    resp.content = '{"decision": "APPROVE", "reasoning": "OK", "confidence": 0.9}'
    mock_llm.invoke.return_value = resp

    with patch("src.nodes.approve.get_llm", return_value=mock_llm):
        state = _run_invoice(str(DATA_DIR / "invoice_1016.json"))

    assert state.get("status") == "rejected"
    vr = state.get("validation_result")
    unknown_flags = [f for f in vr.flags if f.category == "unknown_item"]
    assert len(unknown_flags) == 1
    assert "WidgetC" in unknown_flags[0].message
