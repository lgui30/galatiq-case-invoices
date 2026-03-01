"""
Tests for src/graph.py — LangGraph StateGraph wiring.

Tests:
  - Graph compiles without errors
  - route_after_ingestion: error -> reject, issues -> retry ingest, success -> validate
  - route_after_validation: failed -> reject, passed -> approve
  - route_after_approval: rejected -> reject, approved -> pay
  - Happy path: INV-1001 routed correctly using mocked nodes (no real LLM needed)
"""
from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from src.graph import (
    build_graph,
    route_after_approval,
    route_after_ingestion,
    route_after_validation,
)
from src.models import (
    ApprovalResult,
    InvoiceData,
    LineItem,
    PaymentResult,
    ValidationResult,
)
from src.state import InvoiceState


# ---------------------------------------------------------------------------
# route_after_ingestion
# ---------------------------------------------------------------------------


def test_route_after_ingestion_error() -> None:
    state: InvoiceState = {"status": "error", "ingestion_issues": ["Parse error"]}  # type: ignore[typeddict-item]
    assert route_after_ingestion(state) == "reject"


def test_route_after_ingestion_retry() -> None:
    """Issues present but no error status -> retry ingest."""
    state: InvoiceState = {"ingestion_issues": ["invoice_number"], "ingestion_attempts": 1}  # type: ignore[typeddict-item]
    assert route_after_ingestion(state) == "ingest"


def test_route_after_ingestion_validate() -> None:
    """No issues -> validate."""
    state: InvoiceState = {"ingestion_issues": [], "ingestion_attempts": 1}  # type: ignore[typeddict-item]
    assert route_after_ingestion(state) == "validate"


def test_route_after_ingestion_empty_state() -> None:
    """Empty state with no issues -> validate."""
    state: InvoiceState = {}  # type: ignore[typeddict-item]
    assert route_after_ingestion(state) == "validate"


# ---------------------------------------------------------------------------
# route_after_validation
# ---------------------------------------------------------------------------


def _make_validation_result(passed: bool) -> ValidationResult:
    return ValidationResult(
        passed=passed,
        flags=[],
        item_matches=[],
        aggregate_quantities={},
        arithmetic_check=None,
    )


def test_route_after_validation_reject() -> None:
    state: InvoiceState = {"validation_result": _make_validation_result(False)}  # type: ignore[typeddict-item]
    assert route_after_validation(state) == "reject"


def test_route_after_validation_approve() -> None:
    state: InvoiceState = {"validation_result": _make_validation_result(True)}  # type: ignore[typeddict-item]
    assert route_after_validation(state) == "approve"


def test_route_after_validation_none_rejects() -> None:
    """Missing validation_result -> reject (safe default)."""
    state: InvoiceState = {}  # type: ignore[typeddict-item]
    assert route_after_validation(state) == "reject"


# ---------------------------------------------------------------------------
# route_after_approval
# ---------------------------------------------------------------------------


def _make_approval_result(decision: str) -> ApprovalResult:
    return ApprovalResult(
        decision=decision,
        prosecution_argument="",
        defense_argument="",
        final_reasoning="",
        risk_score=0.0,
        auto_rejected=False,
        rules_applied=[],
    )


def test_route_after_approval_reject() -> None:
    state: InvoiceState = {"approval_result": _make_approval_result("REJECTED")}  # type: ignore[typeddict-item]
    assert route_after_approval(state) == "reject"


def test_route_after_approval_pay() -> None:
    state: InvoiceState = {"approval_result": _make_approval_result("APPROVED")}  # type: ignore[typeddict-item]
    assert route_after_approval(state) == "pay"


def test_route_after_approval_none_rejects() -> None:
    """Missing approval_result -> reject (safe default)."""
    state: InvoiceState = {}  # type: ignore[typeddict-item]
    assert route_after_approval(state) == "reject"


# ---------------------------------------------------------------------------
# Graph compilation
# ---------------------------------------------------------------------------


def test_build_graph_compiles() -> None:
    """Graph must compile without raising an exception."""
    graph = build_graph()
    assert graph is not None


# ---------------------------------------------------------------------------
# Happy path routing test with mocked nodes
# ---------------------------------------------------------------------------

_INV_1001 = InvoiceData(
    invoice_number="INV-1001",
    vendor="Widgets Inc.",
    date="2026-01-15",
    due_date="2026-02-01",
    line_items=[
        LineItem(item_name="WidgetA", quantity=10, unit_price=250.0, amount=2500.0),
        LineItem(item_name="WidgetB", quantity=5, unit_price=500.0, amount=2500.0),
    ],
    total=5000.0,
    currency="USD",
)

_VALIDATION_PASS = ValidationResult(
    passed=True,
    flags=[],
    item_matches=[],
    aggregate_quantities={"WidgetA": 10.0, "WidgetB": 5.0},
    arithmetic_check=None,
)

_APPROVAL_PASS = ApprovalResult(
    decision="APPROVED",
    prosecution_argument="No concerns",
    defense_argument="Clean invoice",
    final_reasoning="APPROVE",
    risk_score=0.0,
    auto_rejected=False,
    rules_applied=[],
)


def test_happy_path_routing() -> None:
    """
    Invoke the compiled graph with mocked nodes so we don't need real files or LLM.
    Verifies the graph routes read_file -> ingest -> validate -> approve -> pay -> END
    and produces status='approved', payment_result.status='paid'.
    """
    graph = build_graph()

    # Build a state that bypasses the file system and LLM entirely by
    # pre-loading a complete, valid InvoiceState. We patch the node functions
    # so each returns the exact state slice we want.
    def fake_read_file(state: InvoiceState) -> dict[str, Any]:
        return {
            "raw_content": "INVOICE\nVendor: Widgets Inc.\n...",
            "file_format": "txt",
            "audit_log": list(state.get("audit_log") or []) + ["read_file: ok"],
        }

    def fake_ingest(state: InvoiceState) -> dict[str, Any]:
        return {
            "invoice": _INV_1001,
            "ingestion_issues": [],
            "ingestion_attempts": 1,
            "ingestion_confidence": 1.0,
            "audit_log": list(state.get("audit_log") or []) + ["ingest: ok"],
        }

    def fake_validate(state: InvoiceState) -> dict[str, Any]:
        return {
            "validation_result": _VALIDATION_PASS,
            "audit_log": list(state.get("audit_log") or []) + ["validate: ok"],
        }

    def fake_approve(state: InvoiceState) -> dict[str, Any]:
        return {
            "approval_result": _APPROVAL_PASS,
            "audit_log": list(state.get("audit_log") or []) + ["approve: ok"],
        }

    with (
        patch("src.graph.read_file", side_effect=fake_read_file),
        patch("src.graph.ingest", side_effect=fake_ingest),
        patch("src.graph.validate", side_effect=fake_validate),
        patch("src.graph.approve", side_effect=fake_approve),
    ):
        # Build graph inside the patch context so it picks up the patched functions
        g = build_graph()
        initial_state: InvoiceState = {  # type: ignore[typeddict-item]
            "file_path": "data/invoices/invoice_1001.txt",
            "audit_log": [],
        }
        result = g.invoke(initial_state)

    assert result["status"] == "approved"
    assert result["payment_result"].status == "paid"
    assert result["payment_result"].vendor == "Widgets Inc."
    assert result["payment_result"].amount == 5000.0


def test_rejection_routing_after_validation() -> None:
    """Graph routes to reject when validation fails."""
    def fake_read_file(state: InvoiceState) -> dict[str, Any]:
        return {"raw_content": "...", "file_format": "txt", "audit_log": []}

    def fake_ingest(state: InvoiceState) -> dict[str, Any]:
        return {
            "invoice": _INV_1001,
            "ingestion_issues": [],
            "ingestion_attempts": 1,
            "audit_log": [],
        }

    def fake_validate(state: InvoiceState) -> dict[str, Any]:
        from src.models import Flag, Severity
        bad_vr = ValidationResult(
            passed=False,
            flags=[Flag(severity=Severity.HARD_FAIL, category="stock_exceeded", message="GadgetX qty 20 > stock 5")],
            item_matches=[],
            aggregate_quantities={},
            arithmetic_check=None,
        )
        return {"validation_result": bad_vr, "audit_log": []}

    with (
        patch("src.graph.read_file", side_effect=fake_read_file),
        patch("src.graph.ingest", side_effect=fake_ingest),
        patch("src.graph.validate", side_effect=fake_validate),
    ):
        g = build_graph()
        result = g.invoke({"file_path": "x.txt", "audit_log": []})  # type: ignore[arg-type]

    assert result["status"] == "rejected"
    assert result["payment_result"].status == "rejected"
    assert result["payment_result"].rejection_stage == "validation"
