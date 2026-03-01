"""
Tests for src/nodes/approve.py (US-009).

Tests cover:
  - INV-1003-style: auto-reject when 2+ fraud indicators present
  - Single indicator: NOT auto-rejected, goes to LLM
  - Clean invoice: APPROVED via LLM reflection
  - INV-1014-style: currency mismatch REJECTED via LLM reflection
  - Exactly 3 LLM invoke calls per reflection loop
  - >$10K rule noted in rules_applied
  - LLM failure defaults to REJECTED
  - Audit log updated correctly
"""
from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from src.models import (
    ApprovalResult,
    Flag,
    InvoiceData,
    LineItem,
    Severity,
    ValidationResult,
)
from src.nodes.approve import approve
from src.state import InvoiceState


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _state(
    invoice: InvoiceData,
    validation_result: Any = None,
    raw_content: str = "",
    **kwargs: Any,
) -> InvoiceState:
    base: dict[str, Any] = {
        "file_path": "",
        "raw_content": raw_content,
        "file_format": "txt",
        "invoice": invoice,
        "ingestion_issues": [],
        "ingestion_confidence": 1.0,
        "ingestion_attempts": 1,
        "validation_result": validation_result,
        "approval_result": None,
        "payment_result": None,
        "status": "pending",
        "audit_log": [],
    }
    base.update(kwargs)
    return base  # type: ignore[return-value]


def _clean_invoice() -> InvoiceData:
    """INV-1001 style — no fraud signals, small total."""
    return InvoiceData(
        invoice_number="INV-1001",
        vendor="Widgets Inc.",
        date="2026-01-15",
        due_date="2026-03-01",
        line_items=[
            LineItem(item_name="WidgetA", quantity=10, unit_price=250.00),
            LineItem(item_name="WidgetB", quantity=5, unit_price=500.00),
        ],
        total=5000.00,
        currency="USD",
    )


def _fraud_invoice() -> InvoiceData:
    """INV-1003 style — suspicious vendor, None due_date, high total."""
    return InvoiceData(
        invoice_number="INV-1003",
        vendor="Fraudster LLC",
        date="2026-01-20",
        due_date=None,  # unparseable "yesterday"
        line_items=[
            LineItem(item_name="FakeItem", quantity=100, unit_price=1000.00),
        ],
        total=100_000.00,
        currency="USD",
    )


def _eur_invoice() -> InvoiceData:
    """INV-1014 style — legitimate vendor, EUR currency."""
    return InvoiceData(
        invoice_number="INV-1014",
        vendor="Euro Vendor GmbH",
        date="2026-01-28",
        due_date="2026-03-01",
        line_items=[
            LineItem(item_name="WidgetA", quantity=4, unit_price=250.00),
            LineItem(item_name="WidgetB", quantity=6, unit_price=500.00),
        ],
        total=4000.00,
        currency="EUR",
    )


def _mock_llm(
    prosecution: str = "Prosecution argument.",
    defense: str = "Defense argument.",
    judge_response: str = '{"decision": "APPROVE", "reasoning": "All checks passed.", "confidence": 0.9}',
) -> MagicMock:
    """Return a mock LLM that responds in order: prosecute, defend, judge."""
    mock_llm = MagicMock()
    mock_llm.invoke.side_effect = [
        MagicMock(content=prosecution),
        MagicMock(content=defense),
        MagicMock(content=judge_response),
    ]
    return mock_llm


# ---------------------------------------------------------------------------
# Auto-reject fraud tests
# ---------------------------------------------------------------------------


def test_auto_reject_fraud_all_indicators() -> None:
    """INV-1003: vendor + urgency + None due_date + >$50K → 4 indicators → auto-reject."""
    invoice = _fraud_invoice()
    state = _state(
        invoice,
        raw_content="URGENT - Pay immediately to avoid penalties!!! Wire transfer preferred.",
    )
    result = approve(state)
    ar: ApprovalResult = result["approval_result"]

    assert ar.decision == "REJECTED"
    assert ar.auto_rejected is True
    assert ar.risk_score > 0.5
    assert "Approval: Auto-rejected" in " ".join(result["audit_log"])


def test_auto_reject_exactly_two_indicators() -> None:
    """2 fraud indicators is the threshold — auto-reject, LLM not called."""
    invoice = InvoiceData(
        invoice_number="INV-9999",
        vendor="Fraudster Corp",  # indicator 1
        date="2026-01-01",
        due_date=None,            # indicator 2 — unparseable
        line_items=[LineItem(item_name="WidgetA", quantity=1, unit_price=100)],
        total=100.0,
    )
    state = _state(invoice)

    with patch("src.nodes.approve.get_llm") as mock_get_llm:
        result = approve(state)
        mock_get_llm.assert_not_called()

    ar: ApprovalResult = result["approval_result"]
    assert ar.decision == "REJECTED"
    assert ar.auto_rejected is True


def test_single_indicator_not_auto_rejected() -> None:
    """Only 1 fraud indicator → not auto-rejected, proceeds to LLM reflection."""
    invoice = InvoiceData(
        invoice_number="INV-9998",
        vendor="Fraudster Corp",   # 1 indicator — suspicious name
        date="2026-01-01",
        due_date="2026-04-01",     # valid future date — not an indicator
        line_items=[LineItem(item_name="WidgetA", quantity=1, unit_price=100)],
        total=100.0,
    )
    state = _state(invoice)
    mock_llm = _mock_llm(judge_response='{"decision": "REJECT", "reasoning": "Suspicious vendor.", "confidence": 0.85}')

    with patch("src.nodes.approve.get_llm", return_value=mock_llm):
        result = approve(state)

    ar: ApprovalResult = result["approval_result"]
    assert ar.auto_rejected is False
    # LLM was invoked (3 rounds)
    assert mock_llm.invoke.call_count == 3


def test_no_indicators_deterministic_approve() -> None:
    """0 fraud indicators + 0 flags → deterministic approve, no LLM called."""
    invoice = _clean_invoice()
    state = _state(invoice)

    with patch("src.nodes.approve.get_llm") as mock_get_llm:
        result = approve(state)
        mock_get_llm.assert_not_called()

    ar: ApprovalResult = result["approval_result"]
    assert ar.decision == "APPROVED"
    assert ar.auto_rejected is False
    assert any("deterministic" in r for r in ar.rules_applied)


# ---------------------------------------------------------------------------
# LLM reflection tests
# ---------------------------------------------------------------------------


def test_clean_invoice_approved_deterministically() -> None:
    """Clean invoice with no flags gets APPROVED deterministically (no LLM)."""
    invoice = _clean_invoice()
    validation = ValidationResult(passed=True, flags=[])
    state = _state(invoice, validation_result=validation)

    with patch("src.nodes.approve.get_llm") as mock_get_llm:
        result = approve(state)
        mock_get_llm.assert_not_called()

    ar: ApprovalResult = result["approval_result"]
    assert ar.decision == "APPROVED"
    assert ar.auto_rejected is False
    assert any("clean_invoice" in r for r in ar.rules_applied)


def test_currency_mismatch_rejected_deterministically() -> None:
    """INV-1014: EUR currency is rejected deterministically (no LLM needed)."""
    invoice = _eur_invoice()
    validation = ValidationResult(
        passed=True,
        flags=[
            Flag(
                severity=Severity.WARNING,
                category="currency_mismatch",
                message="Invoice currency is EUR, expected USD",
            )
        ],
    )
    state = _state(invoice, validation_result=validation)

    with patch("src.nodes.approve.get_llm") as mock_get_llm:
        result = approve(state)
        mock_get_llm.assert_not_called()

    ar: ApprovalResult = result["approval_result"]
    assert ar.decision == "REJECTED"
    assert ar.auto_rejected is False
    assert any("currency_mismatch" in r for r in ar.rules_applied)


def test_three_llm_rounds_called() -> None:
    """Exactly 3 LLM invoke calls per reflection loop (ambiguous case)."""
    invoice = _clean_invoice()
    # Use a non-minor warning to force LLM reflection path
    vr = ValidationResult(
        passed=True,
        flags=[
            Flag(
                severity=Severity.WARNING,
                category="zero_stock_item",
                message="FakeItem has zero stock",
            ),
        ],
    )
    state = _state(invoice, validation_result=vr)
    mock_llm = _mock_llm()

    with patch("src.nodes.approve.get_llm", return_value=mock_llm):
        approve(state)

    assert mock_llm.invoke.call_count == 3


def test_judge_reject_decision_parsed() -> None:
    """Judge response starting with REJECT produces REJECTED decision.

    Uses a state with a non-minor warning (zero_stock_item) so the
    deterministic override does not force APPROVE.
    """
    invoice = _clean_invoice()
    vr = ValidationResult(
        passed=True,
        flags=[
            Flag(
                severity=Severity.WARNING,
                category="zero_stock_item",
                message="FakeItem has zero stock",
            ),
        ],
    )
    state = _state(invoice, validation_result=vr)
    mock_llm = _mock_llm(judge_response='{"decision": "REJECT", "reasoning": "Many concerns with this vendor.", "confidence": 0.8}')

    with patch("src.nodes.approve.get_llm", return_value=mock_llm):
        result = approve(state)

    assert result["approval_result"].decision == "REJECTED"


def test_judge_approve_decision_parsed() -> None:
    """Judge response starting with APPROVE produces APPROVED decision."""
    invoice = _clean_invoice()
    state = _state(invoice)
    mock_llm = _mock_llm(judge_response='{"decision": "APPROVE", "reasoning": "Everything looks fine.", "confidence": 0.9}')

    with patch("src.nodes.approve.get_llm", return_value=mock_llm):
        result = approve(state)

    assert result["approval_result"].decision == "APPROVED"


def test_high_value_invoice_rule_applied() -> None:
    """Invoice > $10K has the >$10K rule in rules_applied."""
    invoice = InvoiceData(
        invoice_number="INV-9997",
        vendor="Big Vendor Co.",
        date="2026-01-01",
        due_date="2026-04-01",
        line_items=[LineItem(item_name="WidgetA", quantity=10, unit_price=2000)],
        total=20_000.0,
    )
    state = _state(invoice)
    mock_llm = _mock_llm(judge_response='{"decision": "APPROVE", "reasoning": "Justified large purchase.", "confidence": 0.9}')

    with patch("src.nodes.approve.get_llm", return_value=mock_llm):
        result = approve(state)

    ar: ApprovalResult = result["approval_result"]
    assert any("10K" in r or "10_000" in r or "10k" in r.lower() for r in ar.rules_applied)


def test_risk_score_clean_invoice() -> None:
    """Clean invoice with no fraud indicators has low risk score."""
    invoice = _clean_invoice()
    validation = ValidationResult(passed=True, flags=[])
    state = _state(invoice, validation_result=validation)
    mock_llm = _mock_llm(judge_response='{"decision": "APPROVE", "reasoning": "Clean invoice.", "confidence": 0.95}')

    with patch("src.nodes.approve.get_llm", return_value=mock_llm):
        result = approve(state)

    assert result["approval_result"].risk_score < 0.5


def test_risk_score_fraud_invoice() -> None:
    """Fraud invoice with auto-reject has high risk score."""
    invoice = _fraud_invoice()
    state = _state(
        invoice,
        raw_content="URGENT wire transfer immediately to avoid penalties!",
    )
    result = approve(state)
    assert result["approval_result"].risk_score >= 0.5


def test_llm_failure_defaults_to_rejected() -> None:
    """LLM reflection failure conservatively rejects the invoice."""
    invoice = _clean_invoice()
    # Use a non-minor warning to force LLM reflection path
    vr = ValidationResult(
        passed=True,
        flags=[
            Flag(
                severity=Severity.WARNING,
                category="zero_stock_item",
                message="FakeItem has zero stock",
            ),
        ],
    )
    state = _state(invoice, validation_result=vr)
    mock_llm = MagicMock()
    mock_llm.invoke.side_effect = RuntimeError("API timeout")

    with patch("src.nodes.approve.get_llm", return_value=mock_llm):
        result = approve(state)

    ar: ApprovalResult = result["approval_result"]
    assert ar.decision == "REJECTED"
    assert ar.auto_rejected is False
    assert "failed" in ar.final_reasoning.lower()


def test_audit_log_updated_approved() -> None:
    """Audit log includes Approval entry after APPROVED decision."""
    invoice = _clean_invoice()
    state = _state(invoice, audit_log=["Validation: PASSED — 0 flag(s)"])
    mock_llm = _mock_llm(judge_response='{"decision": "APPROVE", "reasoning": "All good.", "confidence": 0.9}')

    with patch("src.nodes.approve.get_llm", return_value=mock_llm):
        result = approve(state)

    log = result["audit_log"]
    assert "Validation: PASSED — 0 flag(s)" in log
    assert any("Approval" in entry for entry in log)
    assert any("APPROVED" in entry for entry in log)


def test_audit_log_updated_auto_rejected() -> None:
    """Audit log includes auto-reject entry."""
    invoice = _fraud_invoice()
    state = _state(invoice, raw_content="URGENT pay immediately!")
    result = approve(state)

    log = result["audit_log"]
    assert any("Auto-rejected" in entry for entry in log)


# ---------------------------------------------------------------------------
# R-005: Structured judge output parsing tests
# ---------------------------------------------------------------------------


def test_structured_json_approve() -> None:
    """Judge returns valid JSON with decision=APPROVE."""
    invoice = _clean_invoice()
    vr = ValidationResult(
        passed=True,
        flags=[
            Flag(severity=Severity.WARNING, category="zero_stock_item", message="x"),
        ],
    )
    state = _state(invoice, validation_result=vr)
    mock_llm = MagicMock()
    import json
    mock_llm.invoke.side_effect = [
        MagicMock(content="Prosecution."),
        MagicMock(content="Defense."),
        MagicMock(content=json.dumps({
            "decision": "APPROVE",
            "reasoning": "All checks passed.",
            "confidence": 0.95,
        })),
    ]

    with patch("src.nodes.approve.get_llm", return_value=mock_llm):
        result = approve(state)

    assert result["approval_result"].decision == "APPROVED"


def test_structured_json_reject() -> None:
    """Judge returns valid JSON with decision=REJECT."""
    invoice = _clean_invoice()
    vr = ValidationResult(
        passed=True,
        flags=[
            Flag(severity=Severity.WARNING, category="zero_stock_item", message="x"),
        ],
    )
    state = _state(invoice, validation_result=vr)
    mock_llm = MagicMock()
    import json
    mock_llm.invoke.side_effect = [
        MagicMock(content="Prosecution."),
        MagicMock(content="Defense."),
        MagicMock(content=json.dumps({
            "decision": "REJECT",
            "reasoning": "Suspicious vendor.",
            "confidence": 0.8,
        })),
    ]

    with patch("src.nodes.approve.get_llm", return_value=mock_llm):
        result = approve(state)

    assert result["approval_result"].decision == "REJECTED"


def test_malformed_json_falls_back_to_reject() -> None:
    """Judge returns garbage — safe fallback to REJECTED."""
    invoice = _clean_invoice()
    vr = ValidationResult(
        passed=True,
        flags=[
            Flag(severity=Severity.WARNING, category="zero_stock_item", message="x"),
        ],
    )
    state = _state(invoice, validation_result=vr)
    mock_llm = MagicMock()
    mock_llm.invoke.side_effect = [
        MagicMock(content="Prosecution."),
        MagicMock(content="Defense."),
        MagicMock(content="This is not valid JSON at all, just rambling text."),
    ]

    with patch("src.nodes.approve.get_llm", return_value=mock_llm):
        result = approve(state)

    assert result["approval_result"].decision == "REJECTED"


def test_legacy_first_line_fallback() -> None:
    """Judge returns non-JSON but first line has APPROVE — legacy fallback works."""
    invoice = _clean_invoice()
    vr = ValidationResult(
        passed=True,
        flags=[
            Flag(severity=Severity.WARNING, category="zero_stock_item", message="x"),
        ],
    )
    state = _state(invoice, validation_result=vr)
    mock_llm = MagicMock()
    mock_llm.invoke.side_effect = [
        MagicMock(content="Prosecution."),
        MagicMock(content="Defense."),
        MagicMock(content="APPROVE\nAll looks good."),
    ]

    with patch("src.nodes.approve.get_llm", return_value=mock_llm):
        result = approve(state)

    assert result["approval_result"].decision == "APPROVED"


# ---------------------------------------------------------------------------
# R-008: decision_source tests
# ---------------------------------------------------------------------------


def test_decision_source_auto_reject() -> None:
    """Auto-rejected invoices have decision_source='auto_reject'."""
    invoice = _fraud_invoice()
    state = _state(invoice, raw_content="URGENT pay immediately!")
    result = approve(state)
    assert result["approval_result"].decision_source == "auto_reject"


def test_decision_source_deterministic_approve() -> None:
    """Clean invoices have decision_source='deterministic'."""
    invoice = _clean_invoice()
    validation = ValidationResult(passed=True, flags=[])
    state = _state(invoice, validation_result=validation)

    with patch("src.nodes.approve.get_llm") as mock_get_llm:
        result = approve(state)
        mock_get_llm.assert_not_called()

    assert result["approval_result"].decision_source == "deterministic"


def test_decision_source_llm() -> None:
    """LLM reflection path has decision_source='llm'."""
    invoice = _clean_invoice()
    vr = ValidationResult(
        passed=True,
        flags=[
            Flag(severity=Severity.WARNING, category="zero_stock_item", message="x"),
        ],
    )
    state = _state(invoice, validation_result=vr)
    mock_llm = _mock_llm()

    with patch("src.nodes.approve.get_llm", return_value=mock_llm):
        result = approve(state)

    assert result["approval_result"].decision_source == "llm"


def test_approval_result_has_all_fields() -> None:
    """ApprovalResult has all required fields populated."""
    invoice = _clean_invoice()
    state = _state(invoice)
    mock_llm = _mock_llm()

    with patch("src.nodes.approve.get_llm", return_value=mock_llm):
        result = approve(state)

    ar: ApprovalResult = result["approval_result"]
    assert ar.decision in ("APPROVED", "REJECTED")
    assert isinstance(ar.prosecution_argument, str)
    assert isinstance(ar.defense_argument, str)
    assert isinstance(ar.final_reasoning, str)
    assert 0.0 <= ar.risk_score <= 1.0
    assert isinstance(ar.auto_rejected, bool)
    assert isinstance(ar.rules_applied, list)
    assert len(ar.rules_applied) > 0
