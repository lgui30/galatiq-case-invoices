"""
LLM configuration for the invoice processing pipeline.

Tries xAI (Grok) first via XAI_API_KEY, falls back to OpenAI via OPENAI_API_KEY.
Both providers use langchain-openai ChatOpenAI (xAI is OpenAI-compatible).

Provides invoke_with_retry() for bounded retry with exponential backoff.
"""
from __future__ import annotations

import json
import logging
import os
import re
import time
from typing import Any

from langchain_openai import ChatOpenAI

logger = logging.getLogger(__name__)

# Retry configuration
LLM_TIMEOUT = 30  # seconds
LLM_MAX_RETRIES = 2  # total attempts = 1 initial + 2 retries = 3
LLM_BACKOFF_BASE = 1.0  # seconds; doubles each retry

# Exceptions considered retryable (transient)
_RETRYABLE_SUBSTRINGS = (
    "timeout",
    "rate limit",
    "rate_limit",
    "429",
    "503",
    "502",
    "connection",
    "temporary",
    "server error",
    "overloaded",
)


class _LocalResponse:
    """Tiny response wrapper matching LangChain .content shape."""

    def __init__(self, content: str) -> None:
        self.content = content


class LocalMockLLM:
    """Offline fallback LLM simulator for local demos and tests."""

    def invoke(self, prompt: str) -> _LocalResponse:
        parse_marker = "Invoice text:\n"
        if parse_marker in prompt:
            invoice_text = prompt.split(parse_marker, 1)[1]
            return _LocalResponse(_extract_invoice_json(invoice_text))

        prompt_lower = prompt.lower()
        if "argue for rejecting" in prompt_lower:
            return _LocalResponse(
                "Potential concerns include data quality inconsistencies, unusual urgency language, and policy risk."
            )
        if "argue for approving" in prompt_lower:
            return _LocalResponse(
                "Invoice appears operationally necessary with no confirmed hard-fail risk signals."
            )
        if "you must respond with only a valid json object" in prompt_lower:
            decision = "APPROVE"
            reasoning = "No binding reject condition found; approve with standard controls."
            if "currency mismatch" in prompt_lower or "non-usd" in prompt_lower:
                decision = "REJECT"
                reasoning = "Currency mismatch is a binding reject rule."
            if "suspicious vendor name" in prompt_lower or "urgency language" in prompt_lower:
                decision = "REJECT"
                reasoning = "Fraud indicators require rejection."
            return _LocalResponse(
                '{"decision": "%s", "reasoning": "%s", "confidence": 0.75}'
                % (decision, reasoning)
            )

        # Generic fallback to keep flow alive for unknown prompts
        return _LocalResponse("OK")


def _num(value: str | None) -> float | None:
    if value is None:
        return None
    cleaned = value.replace(",", "").replace("O", "0").strip()
    try:
        return float(cleaned)
    except ValueError:
        return None


def _extract_with_patterns(text: str, patterns: list[str]) -> str | None:
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE | re.MULTILINE)
        if match:
            return match.group(1).strip()
    return None


def _extract_invoice_json(text: str) -> str:
    vendor = _extract_with_patterns(
        text,
        [
            r"^\s*(?:Vendor|Vndr|FROM)\s*:\s*(.+)$",
        ],
    ) or ""

    invoice_number = _extract_with_patterns(
        text,
        [
            r"^\s*(?:Invoice Number|Inv #|INV NO)\s*:\s*(.+)$",
            r"\b(INV[\s\-_]?\d{3,})\b",
        ],
    ) or ""
    invoice_number = invoice_number.replace("_", "-").replace(" ", "-").upper()
    if re.fullmatch(r"\d{3,}", invoice_number):
        invoice_number = f"INV-{invoice_number}"

    date = _extract_with_patterns(text, [r"^\s*(?:Date|Dt)\s*:\s*(.+)$"])
    due_date = _extract_with_patterns(
        text, [r"^\s*(?:Due Date|Due Dt|DUE)\s*:\s*(.+)$"]
    )

    currency = "EUR" if "EUR" in text.upper() else "USD"
    payment_terms = _extract_with_patterns(
        text, [r"^\s*(?:Payment Terms|Pymnt Terms|Terms)\s*:\s*(.+)$"]
    )

    line_items: list[dict[str, float | str]] = []
    pattern_qty_unit = re.compile(
        r"^\s*([A-Za-z][A-Za-z0-9 ]+?)\s+qty[: ]\s*([\-0-9.]+)\s+(?:unit price:|@)\s*\$?([0-9,\.O]+)",
        flags=re.IGNORECASE | re.MULTILINE,
    )
    for m in pattern_qty_unit.finditer(text):
        name = m.group(1).strip().replace(" ", "")
        quantity = _num(m.group(2)) or 0.0
        unit_price = _num(m.group(3)) or 0.0
        line_items.append(
            {"item_name": name, "quantity": quantity, "unit_price": unit_price}
        )

    if not line_items:
        pattern_table = re.compile(
            r"^\s*([A-Za-z][A-Za-z0-9 ]+?)\s+([\-0-9.]+)\s+\$?([0-9,\.O]+)\s+\$?([0-9,\.O]+)\s*$",
            flags=re.MULTILINE,
        )
        for m in pattern_table.finditer(text):
            name = m.group(1).strip()
            if name.upper() in {"ITEM", "SUBTOTAL", "TOTAL", "TAX"}:
                continue
            quantity = _num(m.group(2))
            unit_price = _num(m.group(3))
            if quantity is None or unit_price is None:
                continue
            line_items.append(
                {
                    "item_name": name.replace(" ", ""),
                    "quantity": quantity,
                    "unit_price": unit_price,
                }
            )

    subtotal = _num(
        _extract_with_patterns(text, [r"^\s*Subtotal\s*:\s*\$?([0-9,\.O]+)\s*$"])
    )
    tax_amount = _num(
        _extract_with_patterns(
            text,
            [
                r"^\s*Tax(?:\s*\([0-9.%]+\))?\s*:\s*\$?([0-9,\.O]+)\s*$",
            ],
        )
    )
    total = _num(
        _extract_with_patterns(
            text,
            [
                r"^\s*(?:Total Amount|Total|Amt)\s*:\s*\$?([0-9,\.O]+)\s*$",
            ],
        )
    ) or 0.0

    payload = {
        "invoice_number": invoice_number,
        "vendor": vendor,
        "date": date,
        "due_date": due_date,
        "line_items": line_items,
        "subtotal": subtotal,
        "tax_rate": None,
        "tax_amount": tax_amount,
        "total": total,
        "currency": currency,
        "payment_terms": payment_terms,
    }
    return json.dumps(payload)


def _is_retryable(exc: Exception) -> bool:
    """Return True if the exception looks like a transient/retryable error."""
    msg = str(exc).lower()
    return any(s in msg for s in _RETRYABLE_SUBSTRINGS)


def get_llm() -> Any:
    """Return a configured ChatOpenAI instance.

    Priority:
    1. XAI_API_KEY present -> use xAI Grok at https://api.x.ai/v1
    2. OPENAI_API_KEY present -> use OpenAI gpt-4o-mini
    3. Neither -> use LocalMockLLM fallback (offline mode)
    """
    xai_key = os.getenv("XAI_API_KEY")
    if xai_key:
        return ChatOpenAI(
            model="grok-3-mini",
            api_key=xai_key,
            base_url="https://api.x.ai/v1",
            timeout=LLM_TIMEOUT,
        )

    openai_key = os.getenv("OPENAI_API_KEY")
    if openai_key:
        return ChatOpenAI(
            model="gpt-4o-mini",
            api_key=openai_key,
            timeout=LLM_TIMEOUT,
        )

    logger.warning(
        "No API key configured; using LocalMockLLM offline fallback"
    )
    return LocalMockLLM()  # type: ignore[return-value]


def invoke_with_retry(
    llm: Any,
    prompt: str,
    *,
    max_retries: int = LLM_MAX_RETRIES,
    backoff_base: float = LLM_BACKOFF_BASE,
    audit_log: list[str] | None = None,
) -> Any:
    """Invoke an LLM with bounded retry and exponential backoff.

    Args:
        llm: LangChain ChatModel instance.
        prompt: The prompt string to send.
        max_retries: Maximum number of retries after initial attempt.
        backoff_base: Base seconds for exponential backoff.
        audit_log: Optional list to append retry info to.

    Returns:
        The LLM response object.

    Raises:
        The last exception if all attempts fail.
    """
    last_exc: Exception | None = None
    for attempt in range(1 + max_retries):
        try:
            return llm.invoke(prompt)
        except Exception as exc:
            last_exc = exc
            if attempt < max_retries and _is_retryable(exc):
                wait = backoff_base * (2 ** attempt)
                logger.warning(
                    "LLM invoke retry",
                    extra={
                        "attempt": attempt + 1,
                        "max_retries": max_retries,
                        "wait_seconds": wait,
                        "error": str(exc),
                    },
                )
                if audit_log is not None:
                    audit_log.append(
                        f"LLM: Retry {attempt + 1}/{max_retries} after "
                        f"{type(exc).__name__}: {exc}"
                    )
                time.sleep(wait)
            else:
                # Non-retryable or final attempt
                logger.error(
                    "LLM invoke failed",
                    extra={
                        "attempt": attempt + 1,
                        "retryable": _is_retryable(exc),
                        "error": str(exc),
                    },
                )
                raise
    # Should not reach here, but satisfy type checker
    raise last_exc  # type: ignore[misc]
