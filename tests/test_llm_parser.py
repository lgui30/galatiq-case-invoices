"""
Tests for parse_text_with_llm — the LLM-based unstructured text parser.

The LLM is mocked so these tests run without any API key.
They verify that:
  - normalize_text is applied before calling the LLM
  - The LLM JSON response is correctly parsed into InvoiceData
  - normalize_item_name is applied to item names from the LLM response
  - normalize_date is applied to dates from the LLM response
  - Markdown code fences in LLM output are stripped
"""
from __future__ import annotations

import json
import pathlib
from unittest.mock import MagicMock

import pytest

from src.tools.parsers import parse_text_with_llm

INVOICES_DIR = pathlib.Path(__file__).parent.parent / "data" / "invoices"


def _read(filename: str) -> str:
    return (INVOICES_DIR / filename).read_text(encoding="utf-8")


def _make_llm(response_dict: dict) -> MagicMock:
    """Return a mock LLM whose .invoke() returns the given dict as JSON content."""
    mock = MagicMock()
    mock.invoke.return_value.content = json.dumps(response_dict)
    return mock


# ---------------------------------------------------------------------------
# INV-1001 — clean text invoice
# ---------------------------------------------------------------------------

class TestParseLlmINV1001:
    """INV-1001: clean well-formatted text invoice."""

    def setup_method(self) -> None:
        llm = _make_llm({
            "invoice_number": "INV-1001",
            "vendor": "Widgets Inc.",
            "date": "2026-01-15",
            "due_date": "2026-02-01",
            "line_items": [
                {"item_name": "WidgetA", "quantity": 10, "unit_price": 250.00},
                {"item_name": "WidgetB", "quantity": 5, "unit_price": 500.00},
            ],
            "subtotal": 5000.00,
            "tax_rate": 0.0,
            "tax_amount": 0.0,
            "total": 5000.00,
            "currency": "USD",
            "payment_terms": "Net 15",
        })
        self.result = parse_text_with_llm(_read("invoice_1001.txt"), llm)

    def test_invoice_number(self) -> None:
        assert self.result.invoice_number == "INV-1001"

    def test_vendor(self) -> None:
        assert self.result.vendor == "Widgets Inc."

    def test_date(self) -> None:
        assert self.result.date == "2026-01-15"

    def test_due_date(self) -> None:
        assert self.result.due_date == "2026-02-01"

    def test_line_item_count(self) -> None:
        assert len(self.result.line_items) == 2

    def test_first_item(self) -> None:
        item = self.result.line_items[0]
        assert item.item_name == "WidgetA"
        assert item.quantity == 10.0
        assert item.unit_price == 250.0

    def test_second_item(self) -> None:
        item = self.result.line_items[1]
        assert item.item_name == "WidgetB"
        assert item.quantity == 5.0
        assert item.unit_price == 500.0

    def test_total(self) -> None:
        assert self.result.total == pytest.approx(5000.0)

    def test_currency(self) -> None:
        assert self.result.currency == "USD"

    def test_payment_terms(self) -> None:
        assert self.result.payment_terms == "Net 15"


# ---------------------------------------------------------------------------
# INV-1002 — messy abbreviations
# ---------------------------------------------------------------------------

class TestParseLlmINV1002:
    """INV-1002: messy abbreviations (Vndr, Itms, Pymnt) — LLM's semantic job."""

    def setup_method(self) -> None:
        llm = _make_llm({
            "invoice_number": "INV-1002",
            "vendor": "Gadgets Co.",
            "date": "2026-01-30",
            "due_date": "2026-01-30",
            "line_items": [
                {"item_name": "GadgetX", "quantity": 20, "unit_price": 750.00},
            ],
            "subtotal": None,
            "tax_rate": None,
            "tax_amount": None,
            "total": 15000.00,
            "currency": "USD",
            "payment_terms": "Net 30",
        })
        self.result = parse_text_with_llm(_read("invoice_1002.txt"), llm)

    def test_invoice_number(self) -> None:
        assert self.result.invoice_number == "INV-1002"

    def test_vendor(self) -> None:
        assert self.result.vendor == "Gadgets Co."

    def test_date(self) -> None:
        assert self.result.date == "2026-01-30"

    def test_line_item_count(self) -> None:
        assert len(self.result.line_items) == 1

    def test_item(self) -> None:
        item = self.result.line_items[0]
        assert item.item_name == "GadgetX"
        assert item.quantity == 20.0
        assert item.unit_price == 750.0

    def test_total(self) -> None:
        assert self.result.total == pytest.approx(15000.0)


# ---------------------------------------------------------------------------
# normalize_item_name applied to LLM output
# ---------------------------------------------------------------------------

def test_item_name_normalized_from_llm_response() -> None:
    """LLM may return 'Widget A' with a space — normalize_item_name must collapse it."""
    llm = _make_llm({
        "invoice_number": "INV-TEST",
        "vendor": "Test Co.",
        "date": None,
        "due_date": None,
        "line_items": [
            {"item_name": "Widget A", "quantity": 1, "unit_price": 250.0},
            {"item_name": "Gadget X", "quantity": 2, "unit_price": 750.0},
        ],
        "total": 2000.0,
        "currency": "USD",
        "payment_terms": None,
    })
    result = parse_text_with_llm("dummy text", llm)
    assert result.line_items[0].item_name == "WidgetA"
    assert result.line_items[1].item_name == "GadgetX"


# ---------------------------------------------------------------------------
# Markdown code fence stripping
# ---------------------------------------------------------------------------

def test_markdown_code_fence_stripped() -> None:
    """LLM sometimes wraps JSON in ```json ... ``` — must be stripped."""
    mock = MagicMock()
    inner = json.dumps({
        "invoice_number": "INV-FENCE",
        "vendor": "Fence Co.",
        "date": None,
        "due_date": None,
        "line_items": [],
        "total": 0.0,
        "currency": "USD",
        "payment_terms": None,
    })
    mock.invoke.return_value.content = f"```json\n{inner}\n```"
    result = parse_text_with_llm("some text", mock)
    assert result.invoice_number == "INV-FENCE"
    assert result.vendor == "Fence Co."


# ---------------------------------------------------------------------------
# normalize_text is called on raw content before sending to LLM
# ---------------------------------------------------------------------------

def test_normalize_text_applied_before_llm() -> None:
    """OCR artifacts in the invoice text must be cleaned before passing to LLM."""
    from unittest.mock import patch

    mock_llm = _make_llm({
        "invoice_number": "INV-1012",
        "vendor": "QuickShip Distributers",
        "date": "2026-01-26",
        "due_date": "2026-02-25",
        "line_items": [
            {"item_name": "WidgetA", "quantity": 12, "unit_price": 250.0},
        ],
        "total": 9975.0,
        "currency": "USD",
        "payment_terms": "Net 30",
    })

    ocr_text = "DATE: 26-Jan-2O26\nWidgetB 7 $500 $3,500.O0"

    with patch("src.tools.parsers.normalize_text", wraps=lambda x: x) as mock_norm:
        parse_text_with_llm(ocr_text, mock_llm)
        mock_norm.assert_called_once_with(ocr_text)


# ---------------------------------------------------------------------------
# LLM invoked with normalized text
# ---------------------------------------------------------------------------

def test_llm_receives_normalized_text() -> None:
    """The text passed to llm.invoke must have OCR artifacts cleaned."""
    mock_llm = MagicMock()
    mock_llm.invoke.return_value.content = json.dumps({
        "invoice_number": "INV-OCR",
        "vendor": "OCR Corp",
        "date": "2026-01-26",
        "due_date": None,
        "line_items": [{"item_name": "WidgetA", "quantity": 1, "unit_price": 250.0}],
        "total": 250.0,
        "currency": "USD",
        "payment_terms": None,
    })

    # OCR artifact: "2O26" should become "2026" after normalize_text
    ocr_input = "Date: 26-Jan-2O26"
    parse_text_with_llm(ocr_input, mock_llm)

    call_args = mock_llm.invoke.call_args[0][0]  # positional first arg (the prompt)
    # The prompt should contain the normalized date (2026), not the raw OCR (2O26)
    assert "2O26" not in call_args
    assert "2026" in call_args


# ---------------------------------------------------------------------------
# Null date handling
# ---------------------------------------------------------------------------

def test_null_due_date_becomes_none() -> None:
    """LLM returning null for due_date must result in due_date=None."""
    llm = _make_llm({
        "invoice_number": "INV-NULL",
        "vendor": "Test Vendor",
        "date": "2026-01-15",
        "due_date": None,
        "line_items": [],
        "total": 100.0,
        "currency": "USD",
        "payment_terms": None,
    })
    result = parse_text_with_llm("dummy", llm)
    assert result.due_date is None


def test_unparseable_due_date_becomes_none() -> None:
    """LLM returning 'yesterday' for due_date must result in due_date=None."""
    llm = _make_llm({
        "invoice_number": "INV-BAD",
        "vendor": "Test Vendor",
        "date": None,
        "due_date": "yesterday",
        "line_items": [],
        "total": 50.0,
        "currency": "USD",
        "payment_terms": None,
    })
    result = parse_text_with_llm("dummy", llm)
    assert result.due_date is None
