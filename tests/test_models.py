"""Smoke tests for Pydantic models and InvoiceState."""
from src.models import (
    ApprovalResult,
    ArithmeticResult,
    Flag,
    InvoiceData,
    ItemMatch,
    LineItem,
    MatchType,
    PaymentResult,
    Severity,
    ValidationResult,
)
from src.state import InvoiceState


def test_line_item():
    item = LineItem(item_name="WidgetA", quantity=5, unit_price=250.0)
    assert item.item_name == "WidgetA"
    assert item.amount is None


def test_invoice_data_defaults():
    inv = InvoiceData(
        invoice_number="INV-1001",
        vendor="Widgets Inc.",
        line_items=[LineItem(item_name="WidgetA", quantity=5, unit_price=250.0)],
        total=1250.0,
    )
    assert inv.currency == "USD"
    assert inv.revision is None


def test_flag_severity_enum():
    flag = Flag(severity=Severity.HARD_FAIL, category="stock", message="Stock exceeded")
    assert flag.severity == Severity.HARD_FAIL


def test_item_match():
    m = ItemMatch(item_name="Widget A", matched_to="WidgetA", match_type=MatchType.fuzzy, similarity_score=0.9)
    assert m.match_type == MatchType.fuzzy


def test_arithmetic_result():
    ar = ArithmeticResult(computed_total=1250.0, claimed_total=1250.0, matches=True, discrepancy=0.0)
    assert ar.matches is True


def test_validation_result():
    vr = ValidationResult(passed=True)
    assert vr.flags == []


def test_approval_result():
    ar = ApprovalResult(decision="APPROVED")
    assert ar.auto_rejected is False
    assert ar.risk_score == 0.0


def test_payment_result():
    pr = PaymentResult(status="paid", vendor="Widgets Inc.", amount=1250.0)
    assert pr.rejection_reason is None


def test_invoice_state_is_dict():
    state: InvoiceState = {
        "file_path": "data/invoices/invoice_1001.txt",
        "status": "pending",
        "audit_log": [],
        "ingestion_attempts": 0,
    }
    assert state["status"] == "pending"
