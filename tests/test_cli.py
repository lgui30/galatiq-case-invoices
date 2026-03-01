"""
Tests for main.py CLI entry point (US-012).

Tests cover:
  - argparse: --invoice_path= syntax (with equals sign)
  - argparse: --batch= syntax
  - argparse: --format=json vs --format=human
  - Single file mode: calls process_invoice, prints human output
  - Single file mode: JSON output
  - Single file mode: missing file returns exit code 1
  - Batch mode: collects files, processes each
  - Batch mode: empty directory returns exit code 1
  - collect_invoice_files: returns only supported extensions
  - format_human: approved invoice
  - format_human: rejected invoice with flags
  - format_json: returns valid JSON
  - Database is initialised on startup
"""
from __future__ import annotations

import json
import sys
from io import StringIO
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from main import (
    _state_to_dict,
    collect_invoice_files,
    format_human,
    format_json,
    main,
    process_invoice,
)
from src.models import (
    ApprovalResult,
    Flag,
    InvoiceData,
    LineItem,
    PaymentResult,
    Severity,
    ValidationResult,
)
from src.state import InvoiceState

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_approved_state() -> InvoiceState:
    invoice = InvoiceData(
        invoice_number="INV-1001",
        vendor="Widgets Inc.",
        total=5000.00,
        currency="USD",
        line_items=[LineItem(item_name="WidgetA", quantity=20, unit_price=250.00)],
    )
    validation = ValidationResult(
        passed=True,
        flags=[],
        item_matches=[],
        aggregate_quantities={"WidgetA": 20.0},
    )
    approval = ApprovalResult(
        decision="APPROVED",
        prosecution_argument="Minor concern about price.",
        defense_argument="Standard supplier, regular PO.",
        final_reasoning="Invoice is clean. APPROVE.",
        risk_score=0.1,
        auto_rejected=False,
        rules_applied=["standard_review"],
    )
    payment = PaymentResult(
        status="paid",
        vendor="Widgets Inc.",
        amount=5000.00,
    )
    return {
        "file_path": "data/invoices/invoice_1001.txt",
        "raw_content": "...",
        "file_format": "txt",
        "invoice": invoice,
        "ingestion_issues": [],
        "ingestion_confidence": 0.95,
        "ingestion_attempts": 1,
        "validation_result": validation,
        "approval_result": approval,
        "payment_result": payment,
        "status": "approved",
        "audit_log": ["Ingestion: Parsed", "Validation: passed"],
    }


def _make_rejected_state() -> InvoiceState:
    invoice = InvoiceData(
        invoice_number="INV-1002",
        vendor="Acme Supplier",
        total=15000.00,
        currency="USD",
        line_items=[LineItem(item_name="GadgetX", quantity=20, unit_price=750.00)],
    )
    flag = Flag(
        severity=Severity.HARD_FAIL,
        category="stock_exceeded",
        message="GadgetX requested 20, stock 5",
    )
    validation = ValidationResult(
        passed=False,
        flags=[flag],
        item_matches=[],
        aggregate_quantities={"GadgetX": 20.0},
    )
    payment = PaymentResult(
        status="rejected",
        vendor="Acme Supplier",
        amount=15000.00,
        rejection_reason="GadgetX requested 20, stock 5",
        rejection_stage="validation",
    )
    return {
        "file_path": "data/invoices/invoice_1002.txt",
        "raw_content": "...",
        "file_format": "txt",
        "invoice": invoice,
        "ingestion_issues": [],
        "ingestion_confidence": 0.95,
        "ingestion_attempts": 1,
        "validation_result": validation,
        "approval_result": None,
        "payment_result": payment,
        "status": "rejected",
        "audit_log": ["Ingestion: Parsed", "Validation: HARD_FAIL"],
    }


# ---------------------------------------------------------------------------
# format_human tests
# ---------------------------------------------------------------------------


class TestFormatHuman:
    def test_approved_shows_approved_status(self) -> None:
        state = _make_approved_state()
        output = format_human(state, "data/invoices/invoice_1001.txt")
        assert "INV-1001" in output
        assert "Widgets Inc." in output
        assert "APPROVED" in output
        assert "5,000.00" in output

    def test_rejected_shows_rejected_status(self) -> None:
        state = _make_rejected_state()
        output = format_human(state, "data/invoices/invoice_1002.txt")
        assert "INV-1002" in output
        assert "REJECTED" in output

    def test_flags_shown_with_severity(self) -> None:
        state = _make_rejected_state()
        output = format_human(state, "data/invoices/invoice_1002.txt")
        assert "HARD_FAIL" in output
        assert "GadgetX requested 20, stock 5" in output

    def test_payment_paid_shown(self) -> None:
        state = _make_approved_state()
        output = format_human(state, "data/invoices/invoice_1001.txt")
        assert "Paid" in output
        assert "5,000.00" in output

    def test_rejection_stage_shown(self) -> None:
        state = _make_rejected_state()
        output = format_human(state, "data/invoices/invoice_1002.txt")
        assert "validation" in output
        assert "GadgetX requested 20, stock 5" in output

    def test_approval_reasoning_truncated(self) -> None:
        state = _make_approved_state()
        long_reasoning = "x" * 500
        state["approval_result"].final_reasoning = long_reasoning  # type: ignore[union-attr]
        output = format_human(state, "data/invoices/invoice_1001.txt")
        assert "..." in output

    def test_auto_rejected_shows_fraud_message(self) -> None:
        state = _make_rejected_state()
        state["approval_result"] = ApprovalResult(
            decision="REJECTED",
            auto_rejected=True,
            rules_applied=["fraud_heuristics"],
        )
        output = format_human(state, "data/invoices/invoice_1002.txt")
        assert "Auto-rejected" in output or "fraud" in output.lower()


# ---------------------------------------------------------------------------
# format_json tests
# ---------------------------------------------------------------------------


class TestFormatJson:
    def test_returns_valid_json(self) -> None:
        state = _make_approved_state()
        output = format_json(state)
        data = json.loads(output)
        assert isinstance(data, dict)

    def test_json_contains_key_fields(self) -> None:
        state = _make_approved_state()
        data = json.loads(format_json(state))
        assert data["status"] == "approved"
        assert data["invoice"]["invoice_number"] == "INV-1001"
        assert data["payment_result"]["status"] == "paid"

    def test_json_rejected_state(self) -> None:
        state = _make_rejected_state()
        data = json.loads(format_json(state))
        assert data["status"] == "rejected"
        assert data["validation_result"]["passed"] is False


# ---------------------------------------------------------------------------
# _state_to_dict tests
# ---------------------------------------------------------------------------


class TestStateToDict:
    def test_pydantic_models_serialised(self) -> None:
        state = _make_approved_state()
        d = _state_to_dict(state)
        # invoice is a dict now, not a Pydantic object
        assert isinstance(d["invoice"], dict)
        assert d["invoice"]["invoice_number"] == "INV-1001"

    def test_none_values_preserved(self) -> None:
        state = _make_rejected_state()
        d = _state_to_dict(state)
        assert d["approval_result"] is None


# ---------------------------------------------------------------------------
# collect_invoice_files tests
# ---------------------------------------------------------------------------


class TestCollectInvoiceFiles:
    def test_returns_supported_extensions(self, tmp_path: Path) -> None:
        (tmp_path / "inv1.txt").write_text("a")
        (tmp_path / "inv2.json").write_text("{}")
        (tmp_path / "inv3.csv").write_text("a,b")
        (tmp_path / "inv4.xml").write_text("<x/>")
        (tmp_path / "inv5.pdf").write_bytes(b"%PDF")
        (tmp_path / "inv6.py").write_text("# code")
        files = collect_invoice_files(str(tmp_path))
        names = {f.name for f in files}
        assert "inv1.txt" in names
        assert "inv2.json" in names
        assert "inv3.csv" in names
        assert "inv4.xml" in names
        assert "inv5.pdf" in names
        assert "inv6.py" not in names

    def test_returns_sorted(self, tmp_path: Path) -> None:
        (tmp_path / "b.txt").write_text("b")
        (tmp_path / "a.txt").write_text("a")
        files = collect_invoice_files(str(tmp_path))
        assert files[0].name == "a.txt"
        assert files[1].name == "b.txt"

    def test_empty_directory(self, tmp_path: Path) -> None:
        files = collect_invoice_files(str(tmp_path))
        assert files == []


# ---------------------------------------------------------------------------
# main() integration tests (mocked pipeline)
# ---------------------------------------------------------------------------


class TestMain:
    """Test main() with mocked process_invoice and setup_database."""

    def _mock_process(self, state_override: InvoiceState):
        return lambda file_path: state_override

    def test_no_args_returns_1(self, capsys: pytest.CaptureFixture) -> None:
        with patch("sys.argv", ["main.py"]):
            code = main()
        assert code == 1

    def test_single_invoice_human_output(self, tmp_path: Path) -> None:
        invoice_file = tmp_path / "invoice_1001.txt"
        invoice_file.write_text("dummy")
        approved_state = _make_approved_state()

        with (
            patch("main.setup_database"),
            patch("main.process_invoice", return_value=approved_state),
            patch("sys.argv", ["main.py", f"--invoice_path={invoice_file}"]),
        ):
            code = main()

        assert code == 0

    def test_single_invoice_json_output(
        self, tmp_path: Path, capsys: pytest.CaptureFixture
    ) -> None:
        invoice_file = tmp_path / "invoice_1001.txt"
        invoice_file.write_text("dummy")
        approved_state = _make_approved_state()

        with (
            patch("main.setup_database"),
            patch("main.process_invoice", return_value=approved_state),
            patch(
                "sys.argv",
                ["main.py", f"--invoice_path={invoice_file}", "--format=json"],
            ),
        ):
            code = main()

        assert code == 0
        captured = capsys.readouterr()
        data = json.loads(captured.out)
        assert data["status"] == "approved"

    def test_single_invoice_missing_file_returns_1(self, capsys: pytest.CaptureFixture) -> None:
        with (
            patch("main.setup_database"),
            patch("sys.argv", ["main.py", "--invoice_path=/nonexistent/file.txt"]),
        ):
            code = main()
        assert code == 1

    def test_single_invoice_process_exception_returns_1(
        self, tmp_path: Path
    ) -> None:
        invoice_file = tmp_path / "invoice.txt"
        invoice_file.write_text("dummy")

        with (
            patch("main.setup_database"),
            patch("main.process_invoice", side_effect=RuntimeError("boom")),
            patch("sys.argv", ["main.py", f"--invoice_path={invoice_file}"]),
        ):
            code = main()
        assert code == 1

    def test_batch_mode_processes_files(self, tmp_path: Path) -> None:
        (tmp_path / "inv1.txt").write_text("a")
        (tmp_path / "inv2.json").write_text("{}")
        approved_state = _make_approved_state()

        with (
            patch("main.setup_database"),
            patch("main.process_invoice", return_value=approved_state),
            patch("sys.argv", ["main.py", f"--batch={tmp_path}"]),
        ):
            code = main()
        assert code == 0

    def test_batch_mode_json_output(
        self, tmp_path: Path, capsys: pytest.CaptureFixture
    ) -> None:
        (tmp_path / "inv1.txt").write_text("a")
        approved_state = _make_approved_state()

        with (
            patch("main.setup_database"),
            patch("main.process_invoice", return_value=approved_state),
            patch(
                "sys.argv", ["main.py", f"--batch={tmp_path}", "--format=json"]
            ),
        ):
            code = main()

        assert code == 0
        captured = capsys.readouterr()
        data = json.loads(captured.out)
        assert isinstance(data, list)
        assert data[0]["result"]["status"] == "approved"

    def test_batch_empty_directory_returns_1(self, tmp_path: Path) -> None:
        with (
            patch("main.setup_database"),
            patch("sys.argv", ["main.py", f"--batch={tmp_path}"]),
        ):
            code = main()
        assert code == 1

    def test_batch_partial_errors_returns_1(self, tmp_path: Path) -> None:
        (tmp_path / "inv1.txt").write_text("a")
        (tmp_path / "inv2.txt").write_text("b")
        approved_state = _make_approved_state()

        call_count = 0

        def mock_process(file_path: str) -> InvoiceState:
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise RuntimeError("parse error")
            return approved_state

        with (
            patch("main.setup_database"),
            patch("main.process_invoice", side_effect=mock_process),
            patch("sys.argv", ["main.py", f"--batch={tmp_path}"]),
        ):
            code = main()
        assert code == 1

    def test_setup_database_called_on_startup(self, tmp_path: Path) -> None:
        invoice_file = tmp_path / "invoice.txt"
        invoice_file.write_text("dummy")
        approved_state = _make_approved_state()

        with (
            patch("main.setup_database") as mock_setup,
            patch("main.process_invoice", return_value=approved_state),
            patch("sys.argv", ["main.py", f"--invoice_path={invoice_file}"]),
        ):
            main()

        mock_setup.assert_called_once()

    def test_invoice_path_equals_syntax(self, tmp_path: Path) -> None:
        """Critical: --invoice_path= with equals sign must work (README requirement)."""
        invoice_file = tmp_path / "invoice_1001.txt"
        invoice_file.write_text("dummy")
        approved_state = _make_approved_state()

        # argparse handles --key=value natively; this test documents the requirement
        with (
            patch("main.setup_database"),
            patch("main.process_invoice", return_value=approved_state),
            patch("sys.argv", ["main.py", f"--invoice_path={invoice_file}"]),
        ):
            code = main()
        assert code == 0

    def test_no_reset_without_flag(self, tmp_path: Path) -> None:
        """R-006: reset_processed_invoices NOT called without --reset-duplicates."""
        invoice_file = tmp_path / "invoice.txt"
        invoice_file.write_text("dummy")
        approved_state = _make_approved_state()

        with (
            patch("main.setup_database"),
            patch("main.reset_processed_invoices") as mock_reset,
            patch("main.process_invoice", return_value=approved_state),
            patch("sys.argv", ["main.py", f"--invoice_path={invoice_file}"]),
        ):
            main()
        mock_reset.assert_not_called()

    def test_reset_with_flag(self, tmp_path: Path) -> None:
        """R-006: reset_processed_invoices IS called with --reset-duplicates."""
        invoice_file = tmp_path / "invoice.txt"
        invoice_file.write_text("dummy")
        approved_state = _make_approved_state()

        with (
            patch("main.setup_database"),
            patch("main.reset_processed_invoices") as mock_reset,
            patch("main.process_invoice", return_value=approved_state),
            patch(
                "sys.argv",
                ["main.py", f"--invoice_path={invoice_file}", "--reset-duplicates"],
            ),
        ):
            main()
        mock_reset.assert_called_once()
