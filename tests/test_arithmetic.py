from __future__ import annotations

import pytest

from src.models import LineItem
from src.tools.arithmetic import verify_arithmetic


def make_item(name: str, qty: float, price: float) -> LineItem:
    return LineItem(item_name=name, quantity=qty, unit_price=price)


class TestVerifyArithmeticClean:
    """No discrepancy, no tax."""

    def test_matches_true(self):
        items = [make_item("WidgetA", 2, 250.00), make_item("WidgetB", 1, 500.00)]
        result = verify_arithmetic(items, claimed_subtotal=1000.00, claimed_total=1000.00)
        assert result.matches is True
        assert result.discrepancy == 0.0
        assert result.computed_total == 1000.00
        assert result.claimed_total == 1000.00

    def test_single_item(self):
        items = [make_item("GadgetX", 5, 750.00)]
        result = verify_arithmetic(items, claimed_subtotal=3750.00, claimed_total=3750.00)
        assert result.matches is True
        assert result.discrepancy == 0.0

    def test_floating_point_tolerance_passes(self):
        """Tiny floating-point rounding should still match."""
        items = [make_item("WidgetA", 3, 33.33)]
        # 3 * 33.33 = 99.99 exactly
        result = verify_arithmetic(items, claimed_subtotal=None, claimed_total=99.99)
        assert result.matches is True


class TestVerifyArithmeticDiscrepancy:
    """INV-1013: $50 discrepancy with 7% tax."""

    def test_inv_1013_discrepancy(self):
        """
        8 line items, subtotal=21040.00, tax=7%, computed_total=22512.80,
        claimed_total=22562.80 -> discrepancy=50.00
        """
        items = [
            make_item("WidgetA", 15, 250.00),   # 3750
            make_item("WidgetB", 10, 500.00),   # 5000
            make_item("GadgetX", 5, 750.00),    # 3750
            make_item("WidgetA", 5, 240.00),    # 1200
            make_item("WidgetB", 8, 480.00),    # 3840
            make_item("GadgetX", 3, 750.00),    # 2250
            make_item("WidgetA", 2, 250.00),    # 500
            make_item("GadgetX", 1, 750.00),    # 750
        ]
        result = verify_arithmetic(
            items,
            claimed_subtotal=21040.00,
            claimed_total=22562.80,
            tax_rate=0.07,
        )
        assert result.matches is False
        assert result.computed_total == 22512.80
        assert result.claimed_total == 22562.80
        assert result.discrepancy == 50.00

    def test_minor_discrepancy_under_threshold(self):
        """Discrepancy < $0.01 should still match."""
        items = [make_item("WidgetA", 1, 100.00)]
        # Claim is off by $0.005 — within floating-point tolerance
        result = verify_arithmetic(items, claimed_subtotal=None, claimed_total=100.005)
        assert result.matches is True

    def test_discrepancy_exactly_at_threshold(self):
        """Discrepancy of exactly $0.01 is NOT within tolerance."""
        items = [make_item("WidgetA", 1, 100.00)]
        result = verify_arithmetic(items, claimed_subtotal=None, claimed_total=100.01)
        assert result.matches is False
        assert result.discrepancy == pytest.approx(0.01, abs=1e-6)

    def test_negative_discrepancy(self):
        """Invoice claims LESS than computed (underbilling)."""
        items = [make_item("WidgetA", 2, 250.00)]
        result = verify_arithmetic(items, claimed_subtotal=None, claimed_total=400.00)
        assert result.matches is False
        assert result.discrepancy == -100.00


class TestVerifyArithmeticWithTax:
    """Tax rate cases."""

    def test_with_tax_matches(self):
        items = [make_item("WidgetA", 1, 100.00)]
        result = verify_arithmetic(
            items, claimed_subtotal=100.00, claimed_total=110.00, tax_rate=0.10
        )
        assert result.matches is True
        assert result.computed_total == 110.00
        assert result.discrepancy == 0.0

    def test_without_tax_uses_subtotal(self):
        items = [make_item("WidgetA", 4, 250.00)]
        result = verify_arithmetic(items, claimed_subtotal=None, claimed_total=1000.00)
        assert result.computed_total == 1000.00
        assert result.matches is True

    def test_tax_rate_zero(self):
        """Explicit tax_rate=0.0 should behave same as no tax."""
        items = [make_item("WidgetB", 2, 500.00)]
        result = verify_arithmetic(
            items, claimed_subtotal=1000.00, claimed_total=1000.00, tax_rate=0.0
        )
        assert result.matches is True
        assert result.computed_total == 1000.00
