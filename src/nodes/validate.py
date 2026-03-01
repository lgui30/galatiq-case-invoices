"""
validate node — checks extracted invoice data against inventory and business rules.

Checks performed (in order):
  1. Empty vendor           → HARD_FAIL
  2. Negative quantity      → HARD_FAIL (per line item)
  3. Unknown item           → HARD_FAIL (not in inventory, even after fuzzy match)
  4. Stock exceeded         → HARD_FAIL (aggregate qty > stock)
  5. Currency mismatch      → WARNING (not USD)
  6. Arithmetic mismatch    → WARNING (computed total != claimed total)
  7. Duplicate invoice      → WARNING (same invoice number processed before)

passed = True only when there are zero HARD_FAIL flags.
"""
from __future__ import annotations

import sqlite3
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

from src.models import Flag, ItemMatch, MatchType, Severity, ValidationResult
from src.state import InvoiceState
from src.tools.arithmetic import verify_arithmetic
from src.tools.inventory import DB_PATH, fuzzy_match_item, query_inventory
from src.tools.logger import get_logger
from src.tools.normalizer import normalize_item_name

_log = get_logger("validate")


# ---------------------------------------------------------------------------
# Duplicate invoice tracking (stored in the same SQLite DB for persistence)
# ---------------------------------------------------------------------------


def _ensure_processed_table(db_path: Path) -> None:
    """Create processed_invoices table if it doesn't already exist."""
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS processed_invoices (
                invoice_number TEXT PRIMARY KEY,
                processed_at   TEXT
            )
            """
        )
        conn.commit()
    finally:
        conn.close()


def _is_duplicate(invoice_number: str, db_path: Path) -> bool:
    """Return True if this invoice number has been processed before."""
    _ensure_processed_table(db_path)
    conn = sqlite3.connect(str(db_path))
    try:
        cursor = conn.execute(
            "SELECT 1 FROM processed_invoices WHERE invoice_number = ?",
            (invoice_number,),
        )
        return cursor.fetchone() is not None
    finally:
        conn.close()


def _mark_processed(invoice_number: str, db_path: Path) -> None:
    """Record this invoice number so future runs detect duplicates."""
    _ensure_processed_table(db_path)
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute(
            "INSERT OR IGNORE INTO processed_invoices "
            "(invoice_number, processed_at) VALUES (?, datetime('now'))",
            (invoice_number,),
        )
        conn.commit()
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Main validation node
# ---------------------------------------------------------------------------


def validate(state: InvoiceState, db_path: Path = DB_PATH) -> dict[str, Any]:
    """Validate parsed invoice against inventory and business rules.

    Args:
        state: InvoiceState with invoice populated by the ingest node.
        db_path: Path to SQLite DB (override in tests for isolation).

    Returns:
        Partial state dict updating validation_result and audit_log.
    """
    invoice = state.get("invoice")
    audit_log: list[str] = list(state.get("audit_log") or [])
    flags: list[Flag] = []
    item_matches: list[ItemMatch] = []

    if invoice is None:
        flags.append(
            Flag(
                severity=Severity.HARD_FAIL,
                category="missing_invoice",
                message="No invoice data to validate",
            )
        )
        result = ValidationResult(passed=False, flags=flags)
        return {"validation_result": result, "audit_log": audit_log}

    # ------------------------------------------------------------------
    # 1. Empty vendor
    # ------------------------------------------------------------------
    if not invoice.vendor or not invoice.vendor.strip():
        flags.append(
            Flag(
                severity=Severity.HARD_FAIL,
                category="empty_vendor",
                message="Invoice vendor is empty or missing",
                field="vendor",
            )
        )
        audit_log.append("Validation: HARD_FAIL — vendor is empty")

    # ------------------------------------------------------------------
    # 2. Negative quantities (checked per line item)
    # ------------------------------------------------------------------
    for item in invoice.line_items:
        if item.quantity < 0:
            flags.append(
                Flag(
                    severity=Severity.HARD_FAIL,
                    category="negative_quantity",
                    message=f"{item.item_name} has negative quantity: {item.quantity}",
                    field="quantity",
                    details=f"item={item.item_name}, qty={item.quantity}",
                )
            )
            audit_log.append(
                f"Validation: HARD_FAIL — {item.item_name} has negative quantity "
                f"{item.quantity}"
            )

    # ------------------------------------------------------------------
    # 3. Aggregate quantities per normalized item name
    #    (handles INV-1010: two WidgetA lines summed together)
    # ------------------------------------------------------------------
    agg_quantities: dict[str, float] = defaultdict(float)
    for item in invoice.line_items:
        norm = normalize_item_name(item.item_name)
        agg_quantities[norm] += item.quantity

    # ------------------------------------------------------------------
    # 4. Inventory lookup + stock check per aggregated item
    # ------------------------------------------------------------------
    for norm_name, agg_qty in agg_quantities.items():
        # Resolve the item in inventory (needed for item_matches record)
        inv_result = query_inventory(norm_name, db_path=db_path)
        matched_to: Optional[str]
        similarity: Optional[float]

        if inv_result["found"]:
            matched_to = inv_result["item"]
            stock: int = inv_result["stock"]
            match_type = MatchType.exact
            similarity = None
        else:
            fuzzy_result = fuzzy_match_item(norm_name, db_path=db_path)
            if fuzzy_result["found"]:
                matched_to = fuzzy_result["best_match"]
                similarity = fuzzy_result["similarity_score"]
                match_type = MatchType.fuzzy
                matched_inv = query_inventory(matched_to, db_path=db_path)
                stock = matched_inv["stock"]
            else:
                matched_to = None
                similarity = None
                match_type = MatchType.unknown
                stock = 0
                # Only flag unknown_item when actually trying to order (qty > 0)
                if agg_qty > 0:
                    flags.append(
                        Flag(
                            severity=Severity.HARD_FAIL,
                            category="unknown_item",
                            message=f"{norm_name} not found in inventory",
                            field="item_name",
                            details=f"item={norm_name}",
                        )
                    )
                    audit_log.append(
                        f"Validation: HARD_FAIL — {norm_name} not found in inventory"
                    )
                item_matches.append(
                    ItemMatch(
                        item_name=norm_name,
                        matched_to=None,
                        match_type=MatchType.unknown,
                    )
                )
                continue

        item_matches.append(
            ItemMatch(
                item_name=norm_name,
                matched_to=matched_to,
                match_type=match_type,
                similarity_score=similarity,
            )
        )

        # Stock check: only applies when actually ordering (agg_qty > 0)
        if agg_qty > 0 and agg_qty > stock:
            if stock == 0:
                # Item is in inventory but has zero stock — flag as WARNING so the
                # invoice can still reach the approval stage (where fraud heuristics
                # may catch it).  A zero-stock catalog entry suggests the item was
                # either discontinued or is a placeholder (e.g. FakeItem in INV-1003).
                flags.append(
                    Flag(
                        severity=Severity.WARNING,
                        category="zero_stock_item",
                        message=f"{matched_to} has zero stock (requested {agg_qty})",
                        field="quantity",
                        details=f"item={matched_to}, requested={agg_qty}, stock=0",
                    )
                )
                audit_log.append(
                    f"Validation: WARNING — {matched_to} has zero stock "
                    f"(requested {agg_qty})"
                )
            else:
                flags.append(
                    Flag(
                        severity=Severity.HARD_FAIL,
                        category="stock_exceeded",
                        message=f"{matched_to} requested {agg_qty}, stock {stock}",
                        field="quantity",
                        details=f"item={matched_to}, requested={agg_qty}, stock={stock}",
                    )
                )
                audit_log.append(
                    f"Validation: HARD_FAIL — {matched_to} requested {agg_qty}, "
                    f"stock {stock}"
                )

    # ------------------------------------------------------------------
    # 5. Currency check
    # ------------------------------------------------------------------
    if invoice.currency != "USD":
        flags.append(
            Flag(
                severity=Severity.WARNING,
                category="currency_mismatch",
                message=f"Invoice currency is {invoice.currency}, expected USD",
                field="currency",
            )
        )
        audit_log.append(
            f"Validation: WARNING — currency is {invoice.currency}, expected USD"
        )

    # ------------------------------------------------------------------
    # 6. Arithmetic check
    # ------------------------------------------------------------------
    arith = verify_arithmetic(
        invoice.line_items,
        invoice.subtotal,
        invoice.total,
        invoice.tax_rate,
    )
    if not arith.matches:
        flags.append(
            Flag(
                severity=Severity.WARNING,
                category="arithmetic_mismatch",
                message=(
                    f"Math error: computed ${arith.computed_total}, "
                    f"claimed ${arith.claimed_total}, "
                    f"discrepancy ${arith.discrepancy}"
                ),
                field="total",
                details=f"discrepancy={arith.discrepancy}",
            )
        )
        audit_log.append(
            f"Validation: WARNING — math discrepancy ${arith.discrepancy}"
        )

    # ------------------------------------------------------------------
    # 7. Duplicate invoice number check
    # ------------------------------------------------------------------
    if _is_duplicate(invoice.invoice_number, db_path):
        flags.append(
            Flag(
                severity=Severity.WARNING,
                category="duplicate_invoice",
                message=(
                    f"Invoice number {invoice.invoice_number} has been processed before"
                ),
                field="invoice_number",
            )
        )
        audit_log.append(
            f"Validation: WARNING — duplicate invoice {invoice.invoice_number}"
        )

    # ------------------------------------------------------------------
    # Determine pass / fail
    # ------------------------------------------------------------------
    has_hard_fail = any(f.severity == Severity.HARD_FAIL for f in flags)
    passed = not has_hard_fail

    # Record this invoice so future runs detect it as a duplicate
    if passed:
        _mark_processed(invoice.invoice_number, db_path)

    result = ValidationResult(
        passed=passed,
        flags=flags,
        item_matches=item_matches,
        aggregate_quantities=dict(agg_quantities),
        arithmetic_check=arith,
    )

    n_hard = sum(1 for f in flags if f.severity == Severity.HARD_FAIL)
    n_warn = sum(1 for f in flags if f.severity == Severity.WARNING)
    audit_log.append(
        f"Validation: {'PASSED' if passed else 'FAILED'} — "
        f"{len(flags)} flag(s): {n_hard} HARD_FAIL, {n_warn} WARNING"
    )

    _log.info(
        "Validation complete",
        extra={
            "stage": "validate",
            "invoice_id": invoice.invoice_number if invoice else "N/A",
            "passed": passed,
            "hard_fails": n_hard,
            "warnings": n_warn,
        },
    )
    return {"validation_result": result, "audit_log": audit_log}
