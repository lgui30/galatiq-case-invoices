"""
Tests for src/tools/llm.py invoke_with_retry (R-003).

Covers:
  - Retryable error retried then succeeds
  - Non-retryable error fails fast
  - Max retries exhausted raises last exception
  - Audit log records retry attempts
"""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from src.tools.llm import LocalMockLLM, get_llm, invoke_with_retry, _is_retryable


class TestIsRetryable:
    def test_timeout_is_retryable(self) -> None:
        assert _is_retryable(Exception("Connection timeout")) is True

    def test_rate_limit_is_retryable(self) -> None:
        assert _is_retryable(Exception("rate limit exceeded")) is True

    def test_429_is_retryable(self) -> None:
        assert _is_retryable(Exception("Error 429: too many requests")) is True

    def test_503_is_retryable(self) -> None:
        assert _is_retryable(Exception("503 Service Unavailable")) is True

    def test_value_error_is_not_retryable(self) -> None:
        assert _is_retryable(ValueError("invalid JSON")) is False

    def test_key_error_is_not_retryable(self) -> None:
        assert _is_retryable(KeyError("missing_field")) is False


class TestInvokeWithRetry:
    @patch("src.tools.llm.time.sleep")  # don't actually sleep
    def test_transient_failure_then_success(self, mock_sleep: MagicMock) -> None:
        """Retryable error on first call, success on second."""
        mock_llm = MagicMock()
        success_response = MagicMock(content="result")
        mock_llm.invoke.side_effect = [
            Exception("Connection timeout"),
            success_response,
        ]

        result = invoke_with_retry(mock_llm, "prompt", max_retries=2, backoff_base=0.01)
        assert result == success_response
        assert mock_llm.invoke.call_count == 2

    def test_non_retryable_fails_fast(self) -> None:
        """Non-retryable error raises immediately without retry."""
        mock_llm = MagicMock()
        mock_llm.invoke.side_effect = ValueError("invalid JSON schema")

        with pytest.raises(ValueError, match="invalid JSON"):
            invoke_with_retry(mock_llm, "prompt", max_retries=2)

        assert mock_llm.invoke.call_count == 1

    @patch("src.tools.llm.time.sleep")
    def test_max_retries_exhausted(self, mock_sleep: MagicMock) -> None:
        """All retries exhausted raises last exception."""
        mock_llm = MagicMock()
        mock_llm.invoke.side_effect = Exception("Connection timeout forever")

        with pytest.raises(Exception, match="Connection timeout forever"):
            invoke_with_retry(mock_llm, "prompt", max_retries=2, backoff_base=0.01)

        assert mock_llm.invoke.call_count == 3  # 1 initial + 2 retries

    @patch("src.tools.llm.time.sleep")
    def test_audit_log_records_retries(self, mock_sleep: MagicMock) -> None:
        """Audit log captures retry info."""
        mock_llm = MagicMock()
        success_response = MagicMock(content="ok")
        mock_llm.invoke.side_effect = [
            Exception("rate limit exceeded"),
            success_response,
        ]
        audit: list[str] = []

        invoke_with_retry(
            mock_llm, "prompt", max_retries=2, backoff_base=0.01, audit_log=audit
        )

        assert len(audit) == 1
        assert "Retry" in audit[0]
        assert "rate limit" in audit[0].lower()

    def test_success_on_first_try_no_retry(self) -> None:
        """Successful first call doesn't trigger retry logic."""
        mock_llm = MagicMock()
        success_response = MagicMock(content="result")
        mock_llm.invoke.return_value = success_response

        result = invoke_with_retry(mock_llm, "prompt")
        assert result == success_response
        assert mock_llm.invoke.call_count == 1


class TestGetLlm:
    def test_no_keys_uses_local_mock(self) -> None:
        with patch.dict("os.environ", {}, clear=True):
            llm = get_llm()
        assert isinstance(llm, LocalMockLLM)
