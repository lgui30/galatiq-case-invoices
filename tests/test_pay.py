"""
Tests for src/nodes/pay.py (US-010).

Tests cover:
  - pay(): PaymentResult status='paid', status='approved', audit_log entry
  - pay(): mock_payment called with correct vendor/amount
  - reject() from validation stage: stage='validation', reason from HARD_FAIL flags
  - reject() from approval stage: stage='approval', reason from final_reasoning
  - reject() from ingestion stage: stage='ingestion', reason from ingestion_issues
  - reject() fallback when no invoice data
  - rejection_stage and rejection_reason populated correctly
"""
from __future__ import annotations

from typing import Any
from unittest.mock import patch

import pytest

from src.models import (
    ApprovalResult,
    Flag,
    InvoiceData,
    LineItem,
    PaymentResult,
    Severity,
    ValidationResult,
)
from src.nodes.pay import pay, reject
from src.state import InvoiceState


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _invoice(vendor: str = "Widgets Inc.", total: float = 5000.0) -> InvoiceData:
    return InvoiceData(
        invoice_number="INV-1001",
        vendor=vendor,
        total=total,
        line_items=[LineItem(item_name="WidgetA", quantity=2, unit_price=2500.0)],
    )


def _state(**kwargs: Any) -> InvoiceState:
    base: dict[str, Any] = {
        "file_path": "data/invoices/invoice_1001.txt",
        "raw_content": "raw",
        "file_format": "txt",
        "invoice": _invoice(),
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


def _validation_passed() -> ValidationResult:
    return ValidationResult(passed=True, flags=[])


def _validation_failed(msg: str = "GadgetX requested 20, stock 5") -> ValidationResult:
    return ValidationResult(
        passed=False,
        flags=[Flag(severity=Severity.HARD_FAIL, category="stock_exceeded", message=msg)],
    )


def _approval_approved() -> ApprovalResult:
    return ApprovalResult(
        decision="APPROVED",
        prosecution_argument="Minor concerns.",
        defense_argument="All checks pass.",
        final_reasoning="APPROVE — clean invoice.",
        risk_score=0.1,
    )


def _approval_rejected(reasoning: str = "REJECT — currency mismatch EUR.") -> ApprovalResult:
    return ApprovalResult(
        decision="REJECTED",
        prosecution_argument="Currency is EUR, not USD.",
        defense_argument="The goods are legitimate.",
        final_reasoning=reasoning,
        risk_score=0.75,
    )


# ---------------------------------------------------------------------------
# pay() tests
# ---------------------------------------------------------------------------


class TestPay:
    def test_pay_status_is_approved(self) -> None:
        state = _state(validation_result=_validation_passed())
        result = pay(state)
        assert result["status"] == "approved"

    def test_pay_payment_result_status_paid(self) -> None:
        state = _state(validation_result=_validation_passed())
        result = pay(state)
        pr: PaymentResult = result["payment_result"]
        assert pr.status == "paid"

    def test_pay_payment_result_vendor_and_amount(self) -> None:
        state = _state(invoice=_invoice(vendor="Acme Supplies", total=12345.67))
        result = pay(state)
        pr: PaymentResult = result["payment_result"]
        assert pr.vendor == "Acme Supplies"
        assert pr.amount == 12345.67

    def test_pay_audit_log_updated(self) -> None:
        state = _state(audit_log=["Previous entry"])
        result = pay(state)
        assert len(result["audit_log"]) == 2
        assert "Paid" in result["audit_log"][-1]
        assert "Widgets Inc." in result["audit_log"][-1]

    def test_pay_calls_mock_payment(self, caplog: Any) -> None:
        state = _state(invoice=_invoice(vendor="Best Vendor", total=999.99))
        with caplog.at_level("INFO", logger="invoice_pipeline.pay"):
            pay(state)
        assert any(
            getattr(r, "vendor", None) == "Best Vendor"
            for r in caplog.records
        )

    def test_pay_no_rejection_fields(self) -> None:
        state = _state()
        result = pay(state)
        pr: PaymentResult = result["payment_result"]
        assert pr.rejection_reason is None
        assert pr.rejection_stage is None


# ---------------------------------------------------------------------------
# reject() — validation stage
# ---------------------------------------------------------------------------


class TestRejectValidation:
    def test_reject_stage_is_validation(self) -> None:
        state = _state(validation_result=_validation_failed())
        result = reject(state)
        pr: PaymentResult = result["payment_result"]
        assert pr.rejection_stage == "validation"

    def test_reject_status_is_rejected(self) -> None:
        state = _state(validation_result=_validation_failed())
        result = reject(state)
        assert result["status"] == "rejected"

    def test_reject_payment_result_status_rejected(self) -> None:
        state = _state(validation_result=_validation_failed())
        result = reject(state)
        pr: PaymentResult = result["payment_result"]
        assert pr.status == "rejected"

    def test_reject_reason_from_hard_fail_flag(self) -> None:
        msg = "GadgetX requested 20, stock 5"
        state = _state(validation_result=_validation_failed(msg))
        result = reject(state)
        pr: PaymentResult = result["payment_result"]
        assert msg in pr.rejection_reason  # type: ignore[operator]

    def test_reject_audit_log_updated(self) -> None:
        state = _state(validation_result=_validation_failed())
        result = reject(state)
        assert any("Rejection" in entry for entry in result["audit_log"])
        assert any("validation" in entry for entry in result["audit_log"])


# ---------------------------------------------------------------------------
# reject() — approval stage
# ---------------------------------------------------------------------------


class TestRejectApproval:
    def test_reject_stage_is_approval(self) -> None:
        state = _state(
            validation_result=_validation_passed(),
            approval_result=_approval_rejected(),
        )
        result = reject(state)
        pr: PaymentResult = result["payment_result"]
        assert pr.rejection_stage == "approval"

    def test_reject_reason_from_final_reasoning(self) -> None:
        reasoning = "REJECT — currency mismatch EUR."
        state = _state(
            validation_result=_validation_passed(),
            approval_result=_approval_rejected(reasoning),
        )
        result = reject(state)
        pr: PaymentResult = result["payment_result"]
        assert reasoning in pr.rejection_reason  # type: ignore[operator]

    def test_reject_vendor_and_amount_preserved(self) -> None:
        state = _state(
            invoice=_invoice(vendor="Fraud Co.", total=99999.0),
            approval_result=_approval_rejected(),
        )
        result = reject(state)
        pr: PaymentResult = result["payment_result"]
        assert pr.vendor == "Fraud Co."
        assert pr.amount == 99999.0


# ---------------------------------------------------------------------------
# reject() — ingestion stage
# ---------------------------------------------------------------------------


class TestRejectIngestion:
    def test_reject_stage_is_ingestion_on_error_status(self) -> None:
        state = _state(status="error", ingestion_issues=["Missing invoice_number"])
        result = reject(state)
        pr: PaymentResult = result["payment_result"]
        assert pr.rejection_stage == "ingestion"

    def test_reject_reason_from_ingestion_issues(self) -> None:
        issues = ["Missing invoice_number", "Missing vendor"]
        state = _state(status="error", ingestion_issues=issues)
        result = reject(state)
        pr: PaymentResult = result["payment_result"]
        assert "Missing invoice_number" in pr.rejection_reason  # type: ignore[operator]

    def test_reject_no_invoice_fallback(self) -> None:
        """reject() handles missing invoice gracefully."""
        state = _state(invoice=None, status="error", ingestion_issues=["Could not parse"])
        result = reject(state)
        pr: PaymentResult = result["payment_result"]
        assert pr.status == "rejected"
        assert pr.rejection_stage == "ingestion"
        assert pr.vendor == "Unknown Vendor"
        assert pr.amount == 0.0
