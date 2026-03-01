"""
Text normalizer for OCR cleanup and field normalization.

All functions are pure Python (deterministic) — no LLM calls.
"""
from __future__ import annotations

import re
from datetime import datetime
from typing import Optional


# ---------------------------------------------------------------------------
# normalize_text — OCR artifact cleanup
# ---------------------------------------------------------------------------

# Matches number-like tokens: sequences of digits, commas, periods, and O (letter)
# that are not adjacent to letters (to avoid matching inside words).
# The replacement function only converts O->0 when the token contains at least one
# real digit, ensuring 'OO' alone (not numeric) stays unchanged.
_NUMERIC_TOKEN_PATTERN = re.compile(r"(?<![A-Za-z])[0-9,.O]+(?![A-Za-z])")


def _replace_o_in_numeric(m: "re.Match[str]") -> str:
    token = m.group(0)
    # Only replace O if the token contains at least one actual digit
    if re.search(r"\d", token):
        return token.replace("O", "0")
    return token


def normalize_text(raw: str) -> str:
    """Replace letter O with digit 0 in numeric contexts only.

    A numeric context is any token composed of digits, commas, periods, and O
    that is not bordered by letters (to avoid corrupting words) AND contains
    at least one real digit (to avoid replacing 'OO' freestanding).

    Examples:
        '2O26'         -> '2026'
        '3,500.O0'     -> '3,500.00'
        '5O.OO'        -> '50.00'      (consecutive Os inside a number)
        'Consolidated' -> 'Consolidated'  (unchanged — O inside a word)
    """
    return _NUMERIC_TOKEN_PATTERN.sub(_replace_o_in_numeric, raw)


# ---------------------------------------------------------------------------
# normalize_item_name — collapse spaces to CamelCase-run
# ---------------------------------------------------------------------------

def normalize_item_name(name: str) -> str:
    """Collapse internal spaces so 'Widget A' -> 'WidgetA', 'Gadget X' -> 'GadgetX'.

    Leading/trailing whitespace is stripped; internal spaces are removed.
    """
    return name.strip().replace(" ", "")


# ---------------------------------------------------------------------------
# normalize_date — parse flexible date strings to ISO YYYY-MM-DD
# ---------------------------------------------------------------------------

_DATE_FORMATS = [
    "%Y-%m-%d",       # 2026-01-15
    "%m/%d/%Y",       # 01/28/2026
    "%d-%b-%Y",       # 26-Jan-2026
    "%b %d %Y",       # Jan 30 2026
    "%B %d %Y",       # January 30 2026
    "%d/%m/%Y",       # 28/01/2026  (day-first slash)
    "%d-%m-%Y",       # 28-01-2026
    "%b %d, %Y",      # Jan 30, 2026
    "%B %d, %Y",      # January 30, 2026
    "%d %b %Y",       # 30 Jan 2026
    "%d %B %Y",       # 30 January 2026
]


def normalize_date(date_str: str) -> Optional[str]:
    """Parse a date string in various formats and return ISO 'YYYY-MM-DD'.

    Returns None if the string cannot be parsed (e.g. 'yesterday', 'N/A', '').

    Examples:
        'Jan 30 2026'   -> '2026-01-30'
        '01/28/2026'    -> '2026-01-28'
        '2026-01-15'    -> '2026-01-15'
        '26-Jan-2026'   -> '2026-01-26'
        'yesterday'     -> None
    """
    if not date_str or not date_str.strip():
        return None

    cleaned = date_str.strip()

    for fmt in _DATE_FORMATS:
        try:
            dt = datetime.strptime(cleaned, fmt)
            return dt.strftime("%Y-%m-%d")
        except ValueError:
            continue

    return None


# ---------------------------------------------------------------------------
# normalize_invoice_number — standardise to INV-XXXX
# ---------------------------------------------------------------------------

# Bare integer, possibly with leading zeros e.g. "1002"
_BARE_NUMBER_PATTERN = re.compile(r"^\d+$")
# "INV 1012" or "INV_1012" (space / underscore separator)
_INV_SPACE_PATTERN = re.compile(r"^([A-Za-z]+)[\s_](\d+)$")


def normalize_invoice_number(raw_id: str) -> str:
    """Normalise invoice number strings to 'INV-XXXX' format.

    Examples:
        'INV 1012'  -> 'INV-1012'
        'INV_1012'  -> 'INV-1012'
        '1002'      -> 'INV-1002'
        'INV-1012'  -> 'INV-1012'  (already normalised)
    """
    cleaned = raw_id.strip()

    # Already in canonical form (e.g. 'INV-1012' or 'inv-1005')
    if re.match(r"^[A-Za-z]+-\d+$", cleaned):
        prefix, number = cleaned.split("-", 1)
        return f"{prefix.upper()}-{number}"

    # Bare number -> prepend "INV-"
    if _BARE_NUMBER_PATTERN.match(cleaned):
        return f"INV-{cleaned}"

    # "INV 1012" or "INV_1012" -> "INV-1012"
    m = _INV_SPACE_PATTERN.match(cleaned)
    if m:
        prefix, number = m.group(1), m.group(2)
        return f"{prefix.upper()}-{number}"

    # Fallback: return as-is (don't corrupt unknown formats)
    return cleaned
