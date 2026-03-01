"""
Tests for src/nodes/validate.py (US-008).

Tests cover:
  - INV-1001: clean happy path passes validation
  - INV-1002: GadgetX qty 20 exceeds stock 5 (HARD_FAIL)
  - INV-1008: SuperGizmo + MegaSprocket unknown items (HARD_FAIL)
  - INV-1009: negative qty + empty vendor (HARD_FAIL)
  - INV-1012: OCR spaces — 'Widget A' / 'Gadget X' resolve via normalize_item_name
  - Duplicate invoice detection (WARNING)
  - Arithmetic mismatch (WARNING)
  - Currency mismatch (WARNING)
  - Aggregate qty across multiple line items of same item
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from src.db.setup import setup_database
from src.models import InvoiceData, LineItem, MatchType, Severity
from src.nodes.validate import validate
from src.state import InvoiceState


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _state(invoice: InvoiceData, **kwargs: Any) -> InvoiceState:
    """Build a minimal InvoiceState with the given invoice."""
    base: dict[str, Any] = {
        "file_path": "",
        "raw_content": "",
        "file_format": "txt",
        "invoice": invoice,
        "ingestion_issues": [],
        "ingestion_confidence": 1.0,
        "ingestion_attempts": 1,
        "validation_result": None,
        "approval_result": None,
        "payment_result": None,
        "status": "pending",
        "audit_log": [],
    }
    base.update(kwargs)
    return base  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def db_path(tmp_path: Path) -> Path:
    """Isolated inventory DB seeded with standard data (WidgetA/B, GadgetX, FakeItem)."""
    path = tmp_path / "test_inventory.db"
    setup_database(path)
    return path


# ---------------------------------------------------------------------------
# Test invoices
# ---------------------------------------------------------------------------


def _inv_1001() -> InvoiceData:
    """Clean invoice: WidgetA x10 (stock 15), WidgetB x5 (stock 10)."""
    return InvoiceData(
        invoice_number="INV-1001",
        vendor="Widgets Inc.",
        line_items=[
            LineItem(item_name="WidgetA", quantity=10, unit_price=250.0),
            LineItem(item_name="WidgetB", quantity=5, unit_price=500.0),
        ],
        subtotal=5000.0,
        total=5000.0,
    )


def _inv_1002() -> InvoiceData:
    """GadgetX qty 20, stock only 5."""
    return InvoiceData(
        invoice_number="INV-1002",
        vendor="Gadgets Co.",
        line_items=[
            LineItem(item_name="GadgetX", quantity=20, unit_price=750.0),
        ],
        total=15000.0,
    )


def _inv_1008() -> InvoiceData:
    """SuperGizmo and MegaSprocket — both absent from inventory."""
    return InvoiceData(
        invoice_number="INV-1008",
        vendor="NoProd Industries",
        line_items=[
            LineItem(item_name="SuperGizmo", quantity=12, unit_price=400.0),
            LineItem(item_name="MegaSprocket", quantity=6, unit_price=850.0),
        ],
        total=9900.0,
    )


def _inv_1009() -> InvoiceData:
    """Negative qty on WidgetA, empty vendor string."""
    return InvoiceData(
        invoice_number="INV-1009",
        vendor="",
        line_items=[
            LineItem(item_name="WidgetA", quantity=-5, unit_price=250.0),
            LineItem(item_name="WidgetB", quantity=2, unit_price=500.0),
        ],
        total=-250.0,
    )


def _inv_1012() -> InvoiceData:
    """OCR-spaced items: 'Widget A' and 'Gadget X' (all within stock after normalising)."""
    return InvoiceData(
        invoice_number="INV-1012",
        vendor="QuickShip Distributors",
        line_items=[
            LineItem(item_name="Widget A", quantity=12, unit_price=250.0),
            LineItem(item_name="WidgetB", quantity=7, unit_price=500.0),
            LineItem(item_name="Gadget X", quantity=4, unit_price=750.0),
        ],
        subtotal=9500.0,
        tax_rate=0.05,
        total=9975.0,
    )


# ---------------------------------------------------------------------------
# INV-1001: happy path
# ---------------------------------------------------------------------------


class TestValidateINV1001:
    def test_passes(self, db_path: Path) -> None:
        result = validate(_state(_inv_1001()), db_path=db_path)
        assert result["validation_result"].passed is True

    def test_no_hard_fail_flags(self, db_path: Path) -> None:
        result = validate(_state(_inv_1001()), db_path=db_path)
        hard_fails = [
            f
            for f in result["validation_result"].flags
            if f.severity == Severity.HARD_FAIL
        ]
        assert hard_fails == []

    def test_item_matches_exact(self, db_path: Path) -> None:
        result = validate(_state(_inv_1001()), db_path=db_path)
        matched = {m.matched_to for m in result["validation_result"].item_matches}
        assert "WidgetA" in matched
        assert "WidgetB" in matched

    def test_aggregate_quantities(self, db_path: Path) -> None:
        result = validate(_state(_inv_1001()), db_path=db_path)
        agg = result["validation_result"].aggregate_quantities
        assert agg["WidgetA"] == 10.0
        assert agg["WidgetB"] == 5.0

    def test_audit_log_passed(self, db_path: Path) -> None:
        result = validate(_state(_inv_1001()), db_path=db_path)
        assert any("PASSED" in e for e in result["audit_log"])

    def test_arithmetic_check_populated(self, db_path: Path) -> None:
        result = validate(_state(_inv_1001()), db_path=db_path)
        assert result["validation_result"].arithmetic_check is not None


# ---------------------------------------------------------------------------
# INV-1002: stock exceeded
# ---------------------------------------------------------------------------


class TestValidateINV1002:
    def test_fails(self, db_path: Path) -> None:
        result = validate(_state(_inv_1002()), db_path=db_path)
        assert result["validation_result"].passed is False

    def test_stock_exceeded_flag(self, db_path: Path) -> None:
        result = validate(_state(_inv_1002()), db_path=db_path)
        hard_fails = [
            f
            for f in result["validation_result"].flags
            if f.severity == Severity.HARD_FAIL
        ]
        assert any(f.category == "stock_exceeded" for f in hard_fails)

    def test_audit_log_mentions_gadgetx(self, db_path: Path) -> None:
        result = validate(_state(_inv_1002()), db_path=db_path)
        log = "\n".join(result["audit_log"])
        assert "GadgetX" in log

    def test_stock_boundary_ok(self, db_path: Path) -> None:
        """qty == stock is acceptable (not exceeded)."""
        inv = InvoiceData(
            invoice_number="INV-BOUNDARY",
            vendor="Test",
            line_items=[LineItem(item_name="GadgetX", quantity=5, unit_price=750.0)],
            total=3750.0,
        )
        result = validate(_state(inv), db_path=db_path)
        vr = result["validation_result"]
        stock_flags = [f for f in vr.flags if f.category == "stock_exceeded"]
        assert stock_flags == []

    def test_stock_boundary_exceeded(self, db_path: Path) -> None:
        """qty == stock + 1 is exceeded."""
        inv = InvoiceData(
            invoice_number="INV-EXCEED",
            vendor="Test",
            line_items=[LineItem(item_name="GadgetX", quantity=6, unit_price=750.0)],
            total=4500.0,
        )
        result = validate(_state(inv), db_path=db_path)
        vr = result["validation_result"]
        stock_flags = [f for f in vr.flags if f.category == "stock_exceeded"]
        assert len(stock_flags) == 1


# ---------------------------------------------------------------------------
# INV-1008: unknown items
# ---------------------------------------------------------------------------


class TestValidateINV1008:
    def test_fails(self, db_path: Path) -> None:
        result = validate(_state(_inv_1008()), db_path=db_path)
        assert result["validation_result"].passed is False

    def test_two_unknown_item_flags(self, db_path: Path) -> None:
        result = validate(_state(_inv_1008()), db_path=db_path)
        unknown_flags = [
            f
            for f in result["validation_result"].flags
            if f.category == "unknown_item"
        ]
        assert len(unknown_flags) == 2

    def test_item_matches_unknown(self, db_path: Path) -> None:
        result = validate(_state(_inv_1008()), db_path=db_path)
        unknown_items = {
            m.item_name
            for m in result["validation_result"].item_matches
            if m.match_type == MatchType.unknown
        }
        assert "SuperGizmo" in unknown_items
        assert "MegaSprocket" in unknown_items


# ---------------------------------------------------------------------------
# INV-1009: negative qty + empty vendor
# ---------------------------------------------------------------------------


class TestValidateINV1009:
    def test_fails(self, db_path: Path) -> None:
        result = validate(_state(_inv_1009()), db_path=db_path)
        assert result["validation_result"].passed is False

    def test_negative_quantity_flag(self, db_path: Path) -> None:
        result = validate(_state(_inv_1009()), db_path=db_path)
        neg_flags = [
            f
            for f in result["validation_result"].flags
            if f.category == "negative_quantity"
        ]
        assert len(neg_flags) >= 1

    def test_empty_vendor_flag(self, db_path: Path) -> None:
        result = validate(_state(_inv_1009()), db_path=db_path)
        vendor_flags = [
            f
            for f in result["validation_result"].flags
            if f.category == "empty_vendor"
        ]
        assert len(vendor_flags) == 1

    def test_multiple_hard_fails(self, db_path: Path) -> None:
        result = validate(_state(_inv_1009()), db_path=db_path)
        hard_fails = [
            f
            for f in result["validation_result"].flags
            if f.severity == Severity.HARD_FAIL
        ]
        assert len(hard_fails) >= 2


# ---------------------------------------------------------------------------
# INV-1012: OCR spaces resolved via normalize_item_name
# ---------------------------------------------------------------------------


class TestValidateINV1012:
    def test_passes(self, db_path: Path) -> None:
        result = validate(_state(_inv_1012()), db_path=db_path)
        assert result["validation_result"].passed is True

    def test_no_unknown_items(self, db_path: Path) -> None:
        result = validate(_state(_inv_1012()), db_path=db_path)
        unknown = [
            m
            for m in result["validation_result"].item_matches
            if m.match_type == MatchType.unknown
        ]
        assert unknown == []

    def test_widget_a_resolves(self, db_path: Path) -> None:
        """'Widget A' → normalize_item_name → 'WidgetA' → exact match."""
        result = validate(_state(_inv_1012()), db_path=db_path)
        matched = {m.matched_to for m in result["validation_result"].item_matches}
        assert "WidgetA" in matched

    def test_gadget_x_resolves(self, db_path: Path) -> None:
        """'Gadget X' → normalize_item_name → 'GadgetX' → exact match."""
        result = validate(_state(_inv_1012()), db_path=db_path)
        matched = {m.matched_to for m in result["validation_result"].item_matches}
        assert "GadgetX" in matched

    def test_no_hard_fail_flags(self, db_path: Path) -> None:
        result = validate(_state(_inv_1012()), db_path=db_path)
        hard_fails = [
            f
            for f in result["validation_result"].flags
            if f.severity == Severity.HARD_FAIL
        ]
        assert hard_fails == []


# ---------------------------------------------------------------------------
# Aggregate quantities (INV-1010 style: same item on multiple lines)
# ---------------------------------------------------------------------------


class TestValidateAggregateQuantities:
    def test_aggregate_within_stock(self, db_path: Path) -> None:
        """Two WidgetA lines: 8 + 4 = 12. Stock = 15. Should pass."""
        inv = InvoiceData(
            invoice_number="INV-1010",
            vendor="Widget World",
            line_items=[
                LineItem(item_name="WidgetA", quantity=8, unit_price=250.0),
                LineItem(item_name="WidgetA", quantity=4, unit_price=240.0),
            ],
            total=3200.0,
        )
        result = validate(_state(inv), db_path=db_path)
        vr = result["validation_result"]
        assert vr.passed is True
        assert vr.aggregate_quantities["WidgetA"] == 12.0

    def test_aggregate_exceeds_stock(self, db_path: Path) -> None:
        """Two WidgetB lines: 7 + 5 = 12. Stock = 10. Should fail."""
        inv = InvoiceData(
            invoice_number="INV-AGG-EXCEED",
            vendor="Widget World",
            line_items=[
                LineItem(item_name="WidgetB", quantity=7, unit_price=500.0),
                LineItem(item_name="WidgetB", quantity=5, unit_price=490.0),
            ],
            total=7050.0,
        )
        result = validate(_state(inv), db_path=db_path)
        vr = result["validation_result"]
        assert vr.passed is False
        stock_flags = [f for f in vr.flags if f.category == "stock_exceeded"]
        assert len(stock_flags) == 1


# ---------------------------------------------------------------------------
# Duplicate invoice detection
# ---------------------------------------------------------------------------


class TestValidateDuplicateDetection:
    def test_first_run_no_duplicate(self, db_path: Path) -> None:
        result = validate(_state(_inv_1001()), db_path=db_path)
        dup_flags = [
            f
            for f in result["validation_result"].flags
            if f.category == "duplicate_invoice"
        ]
        assert dup_flags == []

    def test_second_run_warns_duplicate(self, db_path: Path) -> None:
        validate(_state(_inv_1001()), db_path=db_path)  # first run marks processed
        result = validate(_state(_inv_1001()), db_path=db_path)
        dup_flags = [
            f
            for f in result["validation_result"].flags
            if f.category == "duplicate_invoice"
        ]
        assert len(dup_flags) == 1
        assert dup_flags[0].severity == Severity.WARNING

    def test_duplicate_does_not_cause_hard_fail(self, db_path: Path) -> None:
        """Duplicate is WARNING only — a clean invoice with a duplicate number still passes."""
        validate(_state(_inv_1001()), db_path=db_path)
        result = validate(_state(_inv_1001()), db_path=db_path)
        vr = result["validation_result"]
        hard_fails = [f for f in vr.flags if f.severity == Severity.HARD_FAIL]
        assert hard_fails == []
        assert vr.passed is True


# ---------------------------------------------------------------------------
# Arithmetic mismatch
# ---------------------------------------------------------------------------


class TestValidateArithmetic:
    def test_math_discrepancy_warning(self, db_path: Path) -> None:
        """Claimed total is $50 over computed: should produce WARNING, not HARD_FAIL."""
        inv = InvoiceData(
            invoice_number="INV-ARITH",
            vendor="Test Vendor",
            line_items=[
                LineItem(item_name="WidgetA", quantity=5, unit_price=250.0),
            ],
            total=1300.0,  # computed = 1250.0 → discrepancy = 50.0
        )
        result = validate(_state(inv), db_path=db_path)
        vr = result["validation_result"]
        arith_flags = [f for f in vr.flags if f.category == "arithmetic_mismatch"]
        assert len(arith_flags) == 1
        assert arith_flags[0].severity == Severity.WARNING

    def test_correct_arithmetic_no_flag(self, db_path: Path) -> None:
        """When claimed total matches computed total, no arithmetic flag."""
        result = validate(_state(_inv_1001()), db_path=db_path)
        arith_flags = [
            f
            for f in result["validation_result"].flags
            if f.category == "arithmetic_mismatch"
        ]
        assert arith_flags == []


# ---------------------------------------------------------------------------
# Currency mismatch
# ---------------------------------------------------------------------------


class TestValidateCurrencyMismatch:
    def test_eur_currency_warning(self, db_path: Path) -> None:
        inv = InvoiceData(
            invoice_number="INV-EUR",
            vendor="Euro Supplier",
            line_items=[LineItem(item_name="WidgetA", quantity=3, unit_price=250.0)],
            total=750.0,
            currency="EUR",
        )
        result = validate(_state(inv), db_path=db_path)
        curr_flags = [
            f
            for f in result["validation_result"].flags
            if f.category == "currency_mismatch"
        ]
        assert len(curr_flags) == 1
        assert curr_flags[0].severity == Severity.WARNING

    def test_usd_no_currency_flag(self, db_path: Path) -> None:
        result = validate(_state(_inv_1001()), db_path=db_path)
        curr_flags = [
            f
            for f in result["validation_result"].flags
            if f.category == "currency_mismatch"
        ]
        assert curr_flags == []
