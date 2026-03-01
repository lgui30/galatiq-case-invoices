"""
Tests for src/nodes/read_file.py and src/nodes/ingest.py (US-006).
"""
from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from src.models import InvoiceData, LineItem
from src.nodes.ingest import ingest
from src.nodes.read_file import read_file
from src.state import InvoiceState


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _state(**kwargs: Any) -> InvoiceState:
    """Create a minimal InvoiceState for testing."""
    base: dict[str, Any] = {
        "file_path": "",
        "raw_content": "",
        "file_format": "txt",
        "invoice": None,
        "ingestion_issues": [],
        "ingestion_confidence": 0.0,
        "ingestion_attempts": 0,
        "validation_result": None,
        "approval_result": None,
        "payment_result": None,
        "status": "pending",
        "audit_log": [],
    }
    base.update(kwargs)
    return base  # type: ignore[return-value]


_VALID_INVOICE = InvoiceData(
    invoice_number="INV-1001",
    vendor="Widgets Inc.",
    line_items=[LineItem(item_name="WidgetA", quantity=10, unit_price=250.0)],
    total=2500.0,
)

_MISSING_VENDOR = InvoiceData(
    invoice_number="INV-1001",
    vendor="",
    line_items=[LineItem(item_name="WidgetA", quantity=10, unit_price=250.0)],
    total=2500.0,
)

_MISSING_INVOICE_NUMBER = InvoiceData(
    invoice_number="",
    vendor="Widgets Inc.",
    line_items=[LineItem(item_name="WidgetA", quantity=10, unit_price=250.0)],
    total=2500.0,
)

_MISSING_ALL = InvoiceData(
    invoice_number="",
    vendor="",
    line_items=[],
    total=0.0,
)


# ===========================================================================
# read_file tests
# ===========================================================================

class TestReadFileTxt:
    def test_reads_txt_content(self, tmp_path):
        f = tmp_path / "invoice_1001.txt"
        f.write_text("Invoice content here", encoding="utf-8")

        result = read_file(_state(file_path=str(f)))

        assert result["raw_content"] == "Invoice content here"
        assert result["file_format"] == "txt"

    def test_logs_txt_format(self, tmp_path):
        f = tmp_path / "invoice_1001.txt"
        f.write_text("content", encoding="utf-8")

        result = read_file(_state(file_path=str(f)))
        assert any("TXT" in msg for msg in result["audit_log"])


class TestReadFileJson:
    def test_reads_json_content(self, tmp_path):
        f = tmp_path / "invoice_1004.json"
        f.write_text('{"invoice_number": "INV-1004"}', encoding="utf-8")

        result = read_file(_state(file_path=str(f)))
        assert result["file_format"] == "json"
        assert '"invoice_number"' in result["raw_content"]


class TestReadFileCsv:
    def test_reads_csv_content(self, tmp_path):
        f = tmp_path / "invoice_1006.csv"
        f.write_text("field,value\ninvoice_number,INV-1006", encoding="utf-8")

        result = read_file(_state(file_path=str(f)))
        assert result["file_format"] == "csv"
        assert "INV-1006" in result["raw_content"]


class TestReadFileXml:
    def test_reads_xml_content(self, tmp_path):
        f = tmp_path / "invoice_1014.xml"
        f.write_text("<invoice><header/></invoice>", encoding="utf-8")

        result = read_file(_state(file_path=str(f)))
        assert result["file_format"] == "xml"


class TestReadFilePdf:
    def test_pdf_uses_txt_companion_when_present(self, tmp_path):
        pdf = tmp_path / "invoice_1011.pdf"
        pdf.write_bytes(b"fake pdf binary")
        txt = tmp_path / "invoice_1011.txt"
        txt.write_text("Text version of invoice", encoding="utf-8")

        result = read_file(_state(file_path=str(pdf)))

        assert result["file_format"] == "txt"
        assert result["raw_content"] == "Text version of invoice"
        assert any("companion" in msg.lower() for msg in result["audit_log"])

    def test_pdf_without_companion_attempts_pdfplumber(self, tmp_path):
        """Without a .txt companion, pdfplumber is tried (may fail on fake PDF)."""
        pdf = tmp_path / "invoice_1012.pdf"
        pdf.write_bytes(b"not a real pdf")

        result = read_file(_state(file_path=str(pdf)))

        # Should still return a result (even if empty) without raising
        assert "file_format" in result
        assert result["file_format"] == "pdf"


class TestReadFileAuditLog:
    def test_appends_to_existing_log(self, tmp_path):
        f = tmp_path / "test.txt"
        f.write_text("content", encoding="utf-8")
        prior_log = ["prior entry"]

        result = read_file(_state(file_path=str(f), audit_log=prior_log))

        assert "prior entry" in result["audit_log"]
        assert len(result["audit_log"]) >= 2


# ===========================================================================
# ingest tests — parser dispatch
# ===========================================================================

class TestIngestDispatch:
    def test_json_calls_parse_json(self):
        with patch("src.nodes.ingest.parse_json", return_value=_VALID_INVOICE) as mock_p:
            result = ingest(_state(file_format="json", raw_content='{"invoice_number":"INV-1001"}'))

        mock_p.assert_called_once()
        assert result["invoice"] == _VALID_INVOICE

    def test_csv_calls_parse_csv(self):
        with patch("src.nodes.ingest.parse_csv", return_value=_VALID_INVOICE) as mock_p:
            result = ingest(_state(file_format="csv", raw_content="field,value"))

        mock_p.assert_called_once()
        assert result["invoice"] == _VALID_INVOICE

    def test_xml_calls_parse_xml(self):
        with patch("src.nodes.ingest.parse_xml", return_value=_VALID_INVOICE) as mock_p:
            result = ingest(_state(file_format="xml", raw_content="<invoice/>"))

        mock_p.assert_called_once()
        assert result["invoice"] == _VALID_INVOICE

    def test_txt_calls_parse_text_with_llm(self):
        mock_llm = MagicMock()
        with patch("src.nodes.ingest.parse_text_with_llm", return_value=_VALID_INVOICE) as mock_p, \
             patch("src.nodes.ingest.get_llm", return_value=mock_llm):
            result = ingest(_state(file_format="txt", raw_content="Invoice text here"))

        mock_p.assert_called_once()
        assert result["invoice"] == _VALID_INVOICE

    def test_pdf_calls_parse_text_with_llm(self):
        mock_llm = MagicMock()
        with patch("src.nodes.ingest.parse_text_with_llm", return_value=_VALID_INVOICE), \
             patch("src.nodes.ingest.get_llm", return_value=mock_llm):
            result = ingest(_state(file_format="pdf", raw_content="PDF extracted text"))

        assert result["invoice"] == _VALID_INVOICE


# ===========================================================================
# ingest tests — audit log and attempt tracking
# ===========================================================================

class TestIngestAttemptTracking:
    def test_increments_attempts_from_zero(self):
        with patch("src.nodes.ingest.parse_json", return_value=_VALID_INVOICE):
            result = ingest(_state(file_format="json", raw_content="{}", ingestion_attempts=0))

        assert result["ingestion_attempts"] == 1

    def test_increments_attempts_from_one(self):
        mock_llm = MagicMock()
        with patch("src.nodes.ingest.parse_text_with_llm", return_value=_VALID_INVOICE), \
             patch("src.nodes.ingest.get_llm", return_value=mock_llm):
            result = ingest(_state(file_format="txt", raw_content="text", ingestion_attempts=1))

        assert result["ingestion_attempts"] == 2

    def test_success_clears_ingestion_issues(self):
        with patch("src.nodes.ingest.parse_json", return_value=_VALID_INVOICE):
            result = ingest(_state(
                file_format="json",
                raw_content="{}",
                ingestion_issues=["vendor"],
            ))

        assert result["ingestion_issues"] == []

    def test_success_logs_extraction_summary(self):
        with patch("src.nodes.ingest.parse_json", return_value=_VALID_INVOICE):
            result = ingest(_state(file_format="json", raw_content="{}"))

        assert any("INV-1001" in msg for msg in result["audit_log"])
        assert any("Widgets Inc." in msg for msg in result["audit_log"])

    def test_success_sets_ingestion_confidence(self):
        with patch("src.nodes.ingest.parse_json", return_value=_VALID_INVOICE):
            result = ingest(_state(file_format="json", raw_content="{}"))

        assert result.get("ingestion_confidence") == 1.0


# ===========================================================================
# ingest tests — critical field checks
# ===========================================================================

class TestIngestCriticalFields:
    def test_json_empty_vendor_passes_ingestion(self):
        """Empty vendor is a validation concern, not an ingestion failure."""
        with patch("src.nodes.ingest.parse_json", return_value=_MISSING_VENDOR):
            result = ingest(_state(file_format="json", raw_content="{}"))

        # Empty vendor should NOT cause an error — validation catches it
        assert result.get("status") != "error"
        assert result["ingestion_issues"] == []

    def test_json_missing_invoice_number_sets_error_immediately(self):
        """Deterministic parsers cannot self-correct — set error on first miss."""
        with patch("src.nodes.ingest.parse_json", return_value=_MISSING_INVOICE_NUMBER):
            result = ingest(_state(file_format="json", raw_content="{}"))

        assert result["status"] == "error"
        assert "invoice_number" in result["ingestion_issues"]

    def test_csv_missing_fields_sets_error(self):
        with patch("src.nodes.ingest.parse_csv", return_value=_MISSING_ALL):
            result = ingest(_state(file_format="csv", raw_content="field,value"))

        assert result["status"] == "error"

    def test_xml_missing_fields_sets_error(self):
        with patch("src.nodes.ingest.parse_xml", return_value=_MISSING_ALL):
            result = ingest(_state(file_format="xml", raw_content="<invoice/>"))

        assert result["status"] == "error"

    def test_txt_first_attempt_missing_allows_retry(self):
        """First LLM attempt with missing fields should NOT set error (graph retries)."""
        mock_llm = MagicMock()
        with patch("src.nodes.ingest.parse_text_with_llm", return_value=_MISSING_INVOICE_NUMBER), \
             patch("src.nodes.ingest.get_llm", return_value=mock_llm):
            result = ingest(_state(
                file_format="txt",
                raw_content="Invoice text",
                ingestion_attempts=0,
            ))

        assert result.get("status") != "error"
        assert "invoice_number" in result["ingestion_issues"]
        assert result["ingestion_attempts"] == 1

    def test_txt_second_attempt_missing_sets_error(self):
        """After 2 LLM attempts still missing → error."""
        mock_llm = MagicMock()
        with patch("src.nodes.ingest.parse_text_with_llm", return_value=_MISSING_INVOICE_NUMBER), \
             patch("src.nodes.ingest.get_llm", return_value=mock_llm):
            result = ingest(_state(
                file_format="txt",
                raw_content="Invoice text",
                ingestion_attempts=1,
                ingestion_issues=["invoice_number"],
            ))

        assert result["status"] == "error"
        assert "invoice_number" in result["ingestion_issues"]

    def test_parse_exception_sets_error(self):
        with patch("src.nodes.ingest.parse_json", side_effect=ValueError("bad JSON")):
            result = ingest(_state(file_format="json", raw_content="not-json"))

        assert result["status"] == "error"
        assert result["invoice"] is None
        assert any("Parse error" in issue for issue in result["ingestion_issues"])


# ===========================================================================
# ingest tests — self-correction hint
# ===========================================================================

class TestIngestParseExceptionRetry:
    """R-004: LLM parse exceptions are retryable for txt/pdf, fail-fast for deterministic."""

    def test_txt_parse_exception_first_attempt_allows_retry(self):
        """LLM parse exception on first attempt for txt — should NOT set error."""
        mock_llm = MagicMock()
        with patch("src.nodes.ingest.parse_text_with_llm", side_effect=ValueError("bad JSON")), \
             patch("src.nodes.ingest.get_llm", return_value=mock_llm):
            result = ingest(_state(
                file_format="txt",
                raw_content="Invoice text",
                ingestion_attempts=0,
            ))

        assert result.get("status") != "error"
        assert result["ingestion_attempts"] == 1
        assert any("Parse error" in issue for issue in result["ingestion_issues"])

    def test_txt_parse_exception_second_attempt_sets_error(self):
        """LLM parse exception on second attempt for txt — terminal error."""
        mock_llm = MagicMock()
        with patch("src.nodes.ingest.parse_text_with_llm", side_effect=ValueError("bad JSON")), \
             patch("src.nodes.ingest.get_llm", return_value=mock_llm):
            result = ingest(_state(
                file_format="txt",
                raw_content="Invoice text",
                ingestion_attempts=1,
                ingestion_issues=["Parse error: bad JSON"],
            ))

        assert result["status"] == "error"

    def test_pdf_parse_exception_first_attempt_allows_retry(self):
        """LLM parse exception on first attempt for pdf — should NOT set error."""
        mock_llm = MagicMock()
        with patch("src.nodes.ingest.parse_text_with_llm", side_effect=RuntimeError("timeout")), \
             patch("src.nodes.ingest.get_llm", return_value=mock_llm):
            result = ingest(_state(
                file_format="pdf",
                raw_content="PDF text",
                ingestion_attempts=0,
            ))

        assert result.get("status") != "error"
        assert result["ingestion_attempts"] == 1

    def test_json_parse_exception_is_immediate_error(self):
        """Deterministic format (json) parse exception — immediate error."""
        with patch("src.nodes.ingest.parse_json", side_effect=ValueError("bad JSON")):
            result = ingest(_state(file_format="json", raw_content="not-json"))

        assert result["status"] == "error"

    def test_csv_parse_exception_is_immediate_error(self):
        """Deterministic format (csv) parse exception — immediate error."""
        with patch("src.nodes.ingest.parse_csv", side_effect=ValueError("bad CSV")):
            result = ingest(_state(file_format="csv", raw_content="bad"))

        assert result["status"] == "error"


class TestIngestSelfCorrection:
    def test_hint_prepended_on_second_attempt(self):
        """On retry, prior missing field names appear in the content sent to LLM."""
        captured: list[str] = []

        def capture_parse(content: str, llm: Any) -> InvoiceData:
            captured.append(content)
            return _VALID_INVOICE

        mock_llm = MagicMock()
        with patch("src.nodes.ingest.parse_text_with_llm", side_effect=capture_parse), \
             patch("src.nodes.ingest.get_llm", return_value=mock_llm):
            ingest(_state(
                file_format="txt",
                raw_content="Invoice text",
                ingestion_attempts=1,
                ingestion_issues=["vendor"],
            ))

        assert captured, "parse_text_with_llm was never called"
        hint_content = captured[0]
        assert "vendor" in hint_content
        assert "previous extraction" in hint_content.lower()

    def test_no_hint_on_first_attempt(self):
        """First attempt passes raw content without any hint prefix."""
        captured: list[str] = []

        def capture_parse(content: str, llm: Any) -> InvoiceData:
            captured.append(content)
            return _VALID_INVOICE

        mock_llm = MagicMock()
        with patch("src.nodes.ingest.parse_text_with_llm", side_effect=capture_parse), \
             patch("src.nodes.ingest.get_llm", return_value=mock_llm):
            ingest(_state(
                file_format="txt",
                raw_content="Invoice text",
                ingestion_attempts=0,
            ))

        assert captured
        assert "previous extraction" not in captured[0].lower()
