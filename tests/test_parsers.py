"""
Tests for src/tools/parsers.py — JSON, CSV (key-value and tabular), XML parsers.
Each test reads an actual invoice file from data/invoices/ to verify real-world parsing.
"""
from __future__ import annotations

import pathlib

import pytest

from src.tools.parsers import parse_csv, parse_json, parse_xml

INVOICES_DIR = pathlib.Path(__file__).parent.parent / "data" / "invoices"


def _read(filename: str) -> str:
    return (INVOICES_DIR / filename).read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# JSON parser tests
# ---------------------------------------------------------------------------

class TestParseJsonClean:
    """INV-1004: clean JSON with nested vendor object."""

    def setup_method(self) -> None:
        self.result = parse_json(_read("invoice_1004.json"))

    def test_invoice_number(self) -> None:
        assert self.result.invoice_number == "INV-1004"

    def test_vendor_extracted_from_nested_object(self) -> None:
        assert self.result.vendor == "Precision Parts Ltd."

    def test_date(self) -> None:
        assert self.result.date == "2026-01-22"

    def test_due_date(self) -> None:
        assert self.result.due_date == "2026-02-22"

    def test_line_item_count(self) -> None:
        assert len(self.result.line_items) == 2

    def test_first_line_item(self) -> None:
        item = self.result.line_items[0]
        assert item.item_name == "WidgetA"
        assert item.quantity == 3.0
        assert item.unit_price == 250.0

    def test_second_line_item(self) -> None:
        item = self.result.line_items[1]
        assert item.item_name == "WidgetB"
        assert item.quantity == 2.0
        assert item.unit_price == 500.0

    def test_subtotal(self) -> None:
        assert self.result.subtotal == 1750.0

    def test_tax_rate(self) -> None:
        assert self.result.tax_rate == pytest.approx(0.08)

    def test_total(self) -> None:
        assert self.result.total == pytest.approx(1890.0)

    def test_currency(self) -> None:
        assert self.result.currency == "USD"

    def test_payment_terms(self) -> None:
        assert self.result.payment_terms == "Net 30"

    def test_no_revision(self) -> None:
        assert self.result.revision is None


class TestParseJsonNulls:
    """INV-1009: JSON with empty vendor, null due_date, negative quantity."""

    def setup_method(self) -> None:
        self.result = parse_json(_read("invoice_1009.json"))

    def test_invoice_number(self) -> None:
        assert self.result.invoice_number == "INV-1009"

    def test_empty_vendor(self) -> None:
        assert self.result.vendor == ""

    def test_null_due_date_becomes_none(self) -> None:
        assert self.result.due_date is None

    def test_negative_quantity(self) -> None:
        assert self.result.line_items[0].quantity == -5.0

    def test_total(self) -> None:
        assert self.result.total == pytest.approx(-250.0)


class TestParseJsonRevision:
    """INV-1004_revised: JSON with revision and notes fields."""

    def setup_method(self) -> None:
        self.result = parse_json(_read("invoice_1004_revised.json"))

    def test_revision(self) -> None:
        assert self.result.revision == "R1"

    def test_notes(self) -> None:
        assert self.result.notes is not None
        assert "Revised" in self.result.notes

    def test_line_item_count(self) -> None:
        assert len(self.result.line_items) == 3


# ---------------------------------------------------------------------------
# CSV key-value parser tests
# ---------------------------------------------------------------------------

class TestParseCsvKeyValue:
    """INV-1006: key-value style CSV (field,value rows)."""

    def setup_method(self) -> None:
        self.result = parse_csv(_read("invoice_1006.csv"))

    def test_invoice_number(self) -> None:
        assert self.result.invoice_number == "INV-1006"

    def test_vendor(self) -> None:
        assert self.result.vendor == "Acme Industrial Supplies"

    def test_date(self) -> None:
        assert self.result.date == "2026-01-25"

    def test_due_date(self) -> None:
        assert self.result.due_date == "2026-02-10"

    def test_line_item_count(self) -> None:
        assert len(self.result.line_items) == 2

    def test_first_item(self) -> None:
        item = self.result.line_items[0]
        assert item.item_name == "WidgetA"
        assert item.quantity == 5.0
        assert item.unit_price == 250.0

    def test_second_item(self) -> None:
        item = self.result.line_items[1]
        assert item.item_name == "WidgetB"
        assert item.quantity == 3.0
        assert item.unit_price == 500.0

    def test_subtotal(self) -> None:
        assert self.result.subtotal == pytest.approx(2750.0)

    def test_total(self) -> None:
        assert self.result.total == pytest.approx(2750.0)

    def test_payment_terms(self) -> None:
        assert self.result.payment_terms == "Net 15"


# ---------------------------------------------------------------------------
# CSV tabular parser tests
# ---------------------------------------------------------------------------

class TestParseCsvTabular:
    """INV-1007: tabular CSV with header row and summary rows."""

    def setup_method(self) -> None:
        self.result = parse_csv(_read("invoice_1007.csv"))

    def test_invoice_number(self) -> None:
        assert self.result.invoice_number == "INV-1007"

    def test_vendor(self) -> None:
        assert self.result.vendor == "MegaWidgets Corp"

    def test_date(self) -> None:
        assert self.result.date == "2026-01-28"

    def test_due_date(self) -> None:
        assert self.result.due_date == "2026-02-28"

    def test_line_item_count(self) -> None:
        # Summary rows (Subtotal/Tax/Total) must NOT be counted as line items
        assert len(self.result.line_items) == 3

    def test_first_item(self) -> None:
        item = self.result.line_items[0]
        assert item.item_name == "WidgetA"
        assert item.quantity == 20.0
        assert item.unit_price == 250.0
        assert item.amount == pytest.approx(5000.0)

    def test_third_item(self) -> None:
        item = self.result.line_items[2]
        assert item.item_name == "GadgetX"
        assert item.quantity == 3.0
        assert item.unit_price == 750.0

    def test_subtotal_from_summary_row(self) -> None:
        assert self.result.subtotal == pytest.approx(14750.0)

    def test_total_from_summary_row(self) -> None:
        assert self.result.total == pytest.approx(15525.0)


class TestParseCsvTabularINV1015:
    """INV-1015: second tabular CSV to confirm reuse."""

    def setup_method(self) -> None:
        self.result = parse_csv(_read("invoice_1015.csv"))

    def test_invoice_number(self) -> None:
        assert self.result.invoice_number == "INV-1015"

    def test_vendor(self) -> None:
        assert self.result.vendor == "Reliable Components Inc."

    def test_line_item_count(self) -> None:
        assert len(self.result.line_items) == 3

    def test_total(self) -> None:
        assert self.result.total == pytest.approx(6500.0)


# ---------------------------------------------------------------------------
# XML parser tests
# ---------------------------------------------------------------------------

class TestParseXml:
    """INV-1014: XML invoice with EUR currency."""

    def setup_method(self) -> None:
        self.result = parse_xml(_read("invoice_1014.xml"))

    def test_invoice_number(self) -> None:
        assert self.result.invoice_number == "INV-1014"

    def test_vendor(self) -> None:
        assert self.result.vendor == "TechParts International"

    def test_date(self) -> None:
        assert self.result.date == "2026-01-26"

    def test_due_date(self) -> None:
        assert self.result.due_date == "2026-02-26"

    def test_currency_eur(self) -> None:
        assert self.result.currency == "EUR"

    def test_line_item_count(self) -> None:
        assert len(self.result.line_items) == 2

    def test_first_item(self) -> None:
        item = self.result.line_items[0]
        assert item.item_name == "WidgetA"
        assert item.quantity == 4.0
        assert item.unit_price == 225.0

    def test_second_item(self) -> None:
        item = self.result.line_items[1]
        assert item.item_name == "WidgetB"
        assert item.quantity == 6.0
        assert item.unit_price == 475.0

    def test_subtotal(self) -> None:
        assert self.result.subtotal == pytest.approx(3750.0)

    def test_tax_rate(self) -> None:
        assert self.result.tax_rate == pytest.approx(0.10)

    def test_tax_amount(self) -> None:
        assert self.result.tax_amount == pytest.approx(375.0)

    def test_total(self) -> None:
        assert self.result.total == pytest.approx(4125.0)

    def test_payment_terms(self) -> None:
        assert self.result.payment_terms == "Net 30"


# ---------------------------------------------------------------------------
# normalize_item_name integration
# ---------------------------------------------------------------------------

def test_json_item_names_are_normalized() -> None:
    """Items with spaces like 'Widget A' should be normalized on parse."""
    content = json_with_spaced_items()
    result = parse_json(content)
    assert result.line_items[0].item_name == "WidgetA"


def json_with_spaced_items() -> str:
    import json
    return json.dumps({
        "invoice_number": "INV-TEST",
        "vendor": "Test Co",
        "total": 250.0,
        "line_items": [
            {"item": "Widget A", "quantity": 1, "unit_price": 250.0}
        ]
    })
