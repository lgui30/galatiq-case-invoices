from __future__ import annotations

from typing import Optional

from src.models import ArithmeticResult, LineItem


def verify_arithmetic(
    line_items: list[LineItem],
    claimed_subtotal: Optional[float],
    claimed_total: float,
    tax_rate: Optional[float] = None,
) -> ArithmeticResult:
    """Compute expected total from line items and compare against claimed total.

    discrepancy = claimed_total - computed_total
    (positive = invoice claims more than computed; negative = claims less)
    matches = True if abs(discrepancy) < $0.01
    """
    computed_subtotal = round(
        sum(item.quantity * item.unit_price for item in line_items), 2
    )

    if tax_rate is not None:
        computed_total = round(computed_subtotal * (1 + tax_rate), 2)
    else:
        computed_total = computed_subtotal

    discrepancy = round(claimed_total - computed_total, 2)
    matches = abs(discrepancy) < 0.01

    return ArithmeticResult(
        computed_total=computed_total,
        claimed_total=round(claimed_total, 2),
        matches=matches,
        discrepancy=discrepancy,
    )
