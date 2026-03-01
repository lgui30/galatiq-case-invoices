"""Tests for src/tools/normalizer.py — US-003."""
from __future__ import annotations

import pytest

from src.tools.normalizer import (
    normalize_date,
    normalize_invoice_number,
    normalize_item_name,
    normalize_text,
)


# ---------------------------------------------------------------------------
# normalize_text — OCR O -> 0
# ---------------------------------------------------------------------------


class TestNormalizeText:
    def test_ocr_year(self):
        """'2O26' -> '2026'"""
        assert normalize_text("2O26") == "2026"

    def test_ocr_decimal(self):
        """'3,500.O0' -> '3,500.00'"""
        assert normalize_text("3,500.O0") == "3,500.00"

    def test_word_unconserved(self):
        """'Consolidated' must NOT be changed."""
        assert normalize_text("Consolidated") == "Consolidated"

    def test_word_with_capital_o(self):
        """'Operations' must NOT be changed."""
        assert normalize_text("Operations") == "Operations"

    def test_mixed_line(self):
        """OCR artifacts inside a larger string."""
        result = normalize_text("Invoice dated 2O26-01-15, total 3,500.O0")
        assert result == "Invoice dated 2026-01-15, total 3,500.00"

    def test_no_change_needed(self):
        """Clean string passes through unchanged."""
        assert normalize_text("2026-01-15") == "2026-01-15"

    def test_multiple_artifacts(self):
        """Multiple O->0 replacements in one string."""
        assert normalize_text("1O0 units @ 5O.OO each") == "100 units @ 50.00 each"

    def test_word_followed_by_digit(self):
        """'CO2' should NOT corrupt to 'C02' — O is after a letter."""
        # 'CO2': C is a letter, O is preceded by 'C' (letter) -> no replacement
        # The lookbehind (?<![A-Za-z]) prevents this
        assert normalize_text("CO2") == "CO2"


# ---------------------------------------------------------------------------
# normalize_item_name — space collapsing
# ---------------------------------------------------------------------------


class TestNormalizeItemName:
    def test_widget_a(self):
        assert normalize_item_name("Widget A") == "WidgetA"

    def test_gadget_x(self):
        assert normalize_item_name("Gadget X") == "GadgetX"

    def test_already_collapsed(self):
        assert normalize_item_name("WidgetA") == "WidgetA"

    def test_leading_trailing_spaces(self):
        assert normalize_item_name("  Widget A  ") == "WidgetA"

    def test_no_spaces(self):
        assert normalize_item_name("GadgetX") == "GadgetX"

    def test_multiple_words(self):
        assert normalize_item_name("Super Gizmo Pro") == "SuperGizmoPro"


# ---------------------------------------------------------------------------
# normalize_date — multi-format parsing
# ---------------------------------------------------------------------------


class TestNormalizeDate:
    def test_iso_format(self):
        assert normalize_date("2026-01-15") == "2026-01-15"

    def test_slash_us_format(self):
        assert normalize_date("01/28/2026") == "2026-01-28"

    def test_abbr_month_space(self):
        assert normalize_date("Jan 30 2026") == "2026-01-30"

    def test_dd_mon_yyyy(self):
        assert normalize_date("26-Jan-2026") == "2026-01-26"

    def test_full_month_name(self):
        assert normalize_date("January 30 2026") == "2026-01-30"

    def test_month_dd_comma_yyyy(self):
        assert normalize_date("Jan 30, 2026") == "2026-01-30"

    def test_unparseable_returns_none(self):
        assert normalize_date("yesterday") is None

    def test_empty_string_returns_none(self):
        assert normalize_date("") is None

    def test_na_returns_none(self):
        assert normalize_date("N/A") is None

    def test_whitespace_only_returns_none(self):
        assert normalize_date("   ") is None


# ---------------------------------------------------------------------------
# normalize_invoice_number — standardise to INV-XXXX
# ---------------------------------------------------------------------------


class TestNormalizeInvoiceNumber:
    def test_already_canonical(self):
        assert normalize_invoice_number("INV-1012") == "INV-1012"

    def test_space_separator(self):
        assert normalize_invoice_number("INV 1012") == "INV-1012"

    def test_underscore_separator(self):
        assert normalize_invoice_number("INV_1012") == "INV-1012"

    def test_bare_number(self):
        assert normalize_invoice_number("1002") == "INV-1002"

    def test_bare_number_leading_zeros(self):
        assert normalize_invoice_number("0042") == "INV-0042"

    def test_with_leading_trailing_spaces(self):
        assert normalize_invoice_number("  INV-1001  ") == "INV-1001"

    def test_lowercase_prefix(self):
        assert normalize_invoice_number("inv-1005") == "INV-1005"

    def test_lowercase_with_space(self):
        assert normalize_invoice_number("inv 1005") == "INV-1005"
