"""
pay / reject nodes — final stage of the invoice pipeline.

pay():    Mock payment execution. Deterministic — no LLM.
reject():  Structured rejection logging. Deterministic — no LLM.
"""
from __future__ import annotations

from src.models import PaymentResult
from src.state import InvoiceState
from src.tools.logger import get_logger

_log = get_logger("pay")


# ---------------------------------------------------------------------------
# Mock payment helper (signature must match README exactly)
# ---------------------------------------------------------------------------


def mock_payment(vendor: str, amount: float) -> dict:
    _log.info("Mock payment sent", extra={"vendor": vendor, "amount": amount})
    return {"status": "success"}


# ---------------------------------------------------------------------------
# pay node
# ---------------------------------------------------------------------------


def pay(state: InvoiceState) -> dict:
    """Execute mock payment and set status='approved'."""
    invoice = state.get("invoice")
    audit_log: list[str] = list(state.get("audit_log") or [])

    vendor = invoice.vendor if invoice else "Unknown Vendor"
    amount = invoice.total if invoice else 0.0

    mock_payment(vendor, amount)

    payment_result = PaymentResult(
        status="paid",
        vendor=vendor,
        amount=amount,
    )

    audit_log.append(f"Payment: Paid {amount} to {vendor}")
    _log.info("Payment executed", extra={"stage": "pay", "vendor": vendor, "amount": amount})

    return {
        "payment_result": payment_result,
        "status": "approved",
        "audit_log": audit_log,
    }


# ---------------------------------------------------------------------------
# reject node
# ---------------------------------------------------------------------------


def _determine_rejection_stage(state: InvoiceState) -> str:
    """Determine which stage caused the rejection."""
    # Check ingestion-level failure first
    if state.get("status") == "error":
        return "ingestion"
    if state.get("ingestion_issues"):
        return "ingestion"

    # Validation failure
    validation_result = state.get("validation_result")
    if validation_result is not None and not validation_result.passed:
        return "validation"

    # Approval failure
    approval_result = state.get("approval_result")
    if approval_result is not None and approval_result.decision == "REJECTED":
        return "approval"

    # Fallback: if we can't determine, use the latest available stage
    if approval_result is not None:
        return "approval"
    if validation_result is not None:
        return "validation"
    return "ingestion"


def _build_rejection_reason(state: InvoiceState, stage: str) -> str:
    """Build a human-readable rejection reason from available state."""
    if stage == "ingestion":
        issues = state.get("ingestion_issues") or []
        if issues:
            return "; ".join(issues)
        return "Ingestion failed — could not extract required invoice fields"

    if stage == "validation":
        validation_result = state.get("validation_result")
        if validation_result:
            hard_fails = [
                f.message
                for f in validation_result.flags
                if f.severity.value == "HARD_FAIL"
            ]
            if hard_fails:
                return "; ".join(hard_fails)
        return "Validation failed"

    # approval stage
    approval_result = state.get("approval_result")
    if approval_result:
        if approval_result.final_reasoning:
            return approval_result.final_reasoning
        if approval_result.prosecution_argument:
            return approval_result.prosecution_argument
    return "Rejected at approval stage"


def reject(state: InvoiceState) -> dict:
    """Log structured rejection and set status='rejected'."""
    invoice = state.get("invoice")
    audit_log: list[str] = list(state.get("audit_log") or [])

    vendor = invoice.vendor if invoice else "Unknown Vendor"
    amount = invoice.total if invoice else 0.0

    stage = _determine_rejection_stage(state)
    reason = _build_rejection_reason(state, stage)

    payment_result = PaymentResult(
        status="rejected",
        vendor=vendor,
        amount=amount,
        rejection_reason=reason,
        rejection_stage=stage,
    )

    audit_log.append(f"Rejection: Rejected at {stage} — {reason}")
    _log.info(
        "Invoice rejected",
        extra={"stage": "reject", "rejection_stage": stage, "vendor": vendor},
    )

    return {
        "payment_result": payment_result,
        "status": "rejected",
        "audit_log": audit_log,
    }
