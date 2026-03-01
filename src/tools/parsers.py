"""
Parsers for structured invoice formats (JSON, CSV, XML) and unstructured text (LLM).

Each parser returns a validated InvoiceData Pydantic model.
"""
from __future__ import annotations

import csv
import json
import re
import xml.etree.ElementTree as ET
from io import StringIO
from typing import Any, Optional

from src.models import InvoiceData, LineItem
from src.tools.llm import invoke_with_retry
from src.tools.normalizer import (
    normalize_date,
    normalize_invoice_number,
    normalize_item_name,
    normalize_text,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _safe_float(value: object) -> Optional[float]:
    """Convert any value to float, stripping commas. Returns None if invalid."""
    if value is None:
        return None
    try:
        return float(str(value).replace(",", "").strip())
    except (ValueError, TypeError):
        return None


# ---------------------------------------------------------------------------
# JSON parser
# ---------------------------------------------------------------------------

def parse_json(content: str) -> InvoiceData:
    """Parse a JSON invoice string into InvoiceData.

    Handles:
    - Nested vendor object: {"name": "...", "address": "..."}
    - Line item key 'item' (vs canonical 'item_name')
    - Null/missing fields (INV-1009: empty vendor, null due_date)
    - Optional 'revision' and 'notes' fields (INV-1004_revised)
    """
    data: dict = json.loads(content)

    # vendor can be a string or {"name": ..., "address": ...}
    vendor_raw = data.get("vendor", "")
    if isinstance(vendor_raw, dict):
        vendor = str(vendor_raw.get("name") or "")
    else:
        vendor = str(vendor_raw or "")

    # Line items — key may be "item" or "item_name"
    line_items: list[LineItem] = []
    for raw in data.get("line_items", []):
        item_name = raw.get("item_name") or raw.get("item") or ""
        item_name = normalize_item_name(str(item_name))
        quantity = _safe_float(raw.get("quantity")) or 0.0
        unit_price = _safe_float(raw.get("unit_price")) or 0.0
        amount = _safe_float(raw.get("amount") or raw.get("line_total"))
        note = raw.get("note")
        line_items.append(LineItem(
            item_name=item_name,
            quantity=quantity,
            unit_price=unit_price,
            amount=amount,
            note=str(note) if note is not None else None,
        ))

    date_raw = data.get("date")
    due_date_raw = data.get("due_date")
    revision_raw = data.get("revision")
    notes_raw = data.get("notes")
    payment_terms_raw = data.get("payment_terms")

    return InvoiceData(
        invoice_number=str(data.get("invoice_number") or ""),
        vendor=vendor,
        date=normalize_date(str(date_raw)) if date_raw else None,
        due_date=normalize_date(str(due_date_raw)) if due_date_raw else None,
        line_items=line_items,
        subtotal=_safe_float(data.get("subtotal")),
        tax_rate=_safe_float(data.get("tax_rate")),
        tax_amount=_safe_float(data.get("tax_amount")),
        total=_safe_float(data.get("total")) or 0.0,
        currency=str(data.get("currency") or "USD"),
        payment_terms=str(payment_terms_raw) if payment_terms_raw else None,
        notes=str(notes_raw) if notes_raw else None,
        revision=str(revision_raw) if revision_raw else None,
    )


# ---------------------------------------------------------------------------
# CSV parser — auto-detects key-value vs tabular
# ---------------------------------------------------------------------------

def _is_key_value_csv(rows: list[list[str]]) -> bool:
    """Return True if the first row is 'field,value' (key-value format)."""
    if not rows:
        return False
    first = [cell.strip().lower() for cell in rows[0]]
    return len(first) >= 2 and first[0] == "field" and first[1] == "value"


def _parse_csv_key_value(rows: list[list[str]]) -> InvoiceData:
    """Parse key-value CSV (INV-1006).

    Rows after the 'field,value' header follow the pattern:
        invoice_number, INV-1006
        vendor, Acme Industrial Supplies
        ...
        item, WidgetA
        quantity, 5
        unit_price, 250.00
        item, WidgetB       <- starts new line item
        ...
        subtotal, 2750.00
        total, 2750.00
    """
    invoice_number = ""
    vendor = ""
    date_str: Optional[str] = None
    due_date_str: Optional[str] = None
    subtotal: Optional[float] = None
    tax_amount: Optional[float] = None
    total: float = 0.0
    currency = "USD"
    payment_terms: Optional[str] = None
    line_items: list[LineItem] = []

    current_name: Optional[str] = None
    current_qty: Optional[float] = None
    current_price: Optional[float] = None

    def flush_item() -> None:
        nonlocal current_name, current_qty, current_price
        if current_name is not None:
            line_items.append(LineItem(
                item_name=normalize_item_name(current_name),
                quantity=current_qty or 0.0,
                unit_price=current_price or 0.0,
            ))
        current_name = None
        current_qty = None
        current_price = None

    # Skip header row (field,value)
    for row in rows[1:]:
        if len(row) < 2:
            continue
        field = row[0].strip().lower()
        value = row[1].strip()

        if field == "invoice_number":
            invoice_number = value
        elif field == "vendor":
            vendor = value
        elif field == "date":
            date_str = value
        elif field == "due_date":
            due_date_str = value
        elif field == "item":
            flush_item()
            current_name = value
        elif field == "quantity":
            current_qty = _safe_float(value)
        elif field == "unit_price":
            current_price = _safe_float(value)
        elif field == "subtotal":
            subtotal = _safe_float(value)
        elif field in ("tax", "tax_amount"):
            tax_amount = _safe_float(value)
        elif field == "total":
            total = _safe_float(value) or 0.0
        elif field == "currency":
            currency = value
        elif field == "payment_terms":
            payment_terms = value

    flush_item()

    return InvoiceData(
        invoice_number=invoice_number,
        vendor=vendor,
        date=normalize_date(date_str) if date_str else None,
        due_date=normalize_date(due_date_str) if due_date_str else None,
        line_items=line_items,
        subtotal=subtotal,
        tax_amount=tax_amount,
        total=total,
        currency=currency,
        payment_terms=payment_terms,
    )


def _parse_csv_tabular(rows: list[list[str]]) -> InvoiceData:
    """Parse tabular CSV (INV-1007, INV-1015).

    Format:
        Invoice Number,Vendor,Date,Due Date,Item,Qty,Unit Price,Line Total
        INV-1007,MegaWidgets Corp,01/28/2026,02/28/2026,WidgetA,20,250.00,5000.00
        ...
        ,,,,,,Subtotal:,14750.00
        ,,,,,,Tax (6%):,885.00
        ,,,,,,Total:,15525.00

    Summary rows (where Invoice Number column is empty) are detected and used
    for subtotal/tax/total extraction but NOT treated as line items.
    """
    headers = [h.strip().lower() for h in rows[0]]

    def find_col(*names: str) -> int:
        """Find column index: exact match first, then substring match."""
        for name in names:
            for i, h in enumerate(headers):
                if h == name:
                    return i
        for name in names:
            for i, h in enumerate(headers):
                if name in h:
                    return i
        return -1

    col_invoice = find_col("invoice number", "invoice_number", "invoice")
    col_vendor = find_col("vendor")
    col_date = find_col("date")           # exact "date" before "due date"
    col_due = find_col("due date", "due_date")
    col_item = find_col("item")
    col_qty = find_col("qty", "quantity")
    col_price = find_col("unit price", "unit_price", "price")
    col_line_total = find_col("line total", "line_total")

    invoice_number = ""
    vendor = ""
    date_str: Optional[str] = None
    due_date_str: Optional[str] = None
    subtotal: Optional[float] = None
    tax_rate: Optional[float] = None
    tax_amount: Optional[float] = None
    total: float = 0.0
    currency = "USD"
    line_items: list[LineItem] = []

    for row in rows[1:]:
        # Pad to header length
        while len(row) < len(headers):
            row.append("")

        inv_val = row[col_invoice].strip() if col_invoice >= 0 else ""

        # Summary row: invoice number column is empty
        if not inv_val:
            # Label is in the col_price column, value in col_line_total
            label_raw = row[col_price].strip().lower() if col_price >= 0 and col_price < len(row) else ""
            value_raw = row[col_line_total].strip() if col_line_total >= 0 and col_line_total < len(row) else ""
            val = _safe_float(value_raw)
            if "subtotal" in label_raw:
                subtotal = val
            elif "tax" in label_raw:
                tax_amount = val
                m = re.search(r"(\d+(?:\.\d+)?)\s*%", label_raw)
                if m:
                    tax_rate = float(m.group(1)) / 100.0
            elif "total" in label_raw:
                total = val or 0.0
            continue

        # First data row sets invoice-level header fields
        if not invoice_number:
            invoice_number = inv_val
        if not vendor and col_vendor >= 0:
            vendor = row[col_vendor].strip()
        if not date_str and col_date >= 0:
            date_str = row[col_date].strip()
        if not due_date_str and col_due >= 0 and col_due != col_date:
            due_date_str = row[col_due].strip()

        item_name = row[col_item].strip() if col_item >= 0 else ""
        qty = _safe_float(row[col_qty]) if col_qty >= 0 else 0.0
        unit_price = _safe_float(row[col_price]) if col_price >= 0 else 0.0
        amount = _safe_float(row[col_line_total]) if col_line_total >= 0 else None

        if item_name:
            line_items.append(LineItem(
                item_name=normalize_item_name(item_name),
                quantity=qty or 0.0,
                unit_price=unit_price or 0.0,
                amount=amount,
            ))

    return InvoiceData(
        invoice_number=invoice_number,
        vendor=vendor,
        date=normalize_date(date_str) if date_str else None,
        due_date=normalize_date(due_date_str) if due_date_str else None,
        line_items=line_items,
        subtotal=subtotal,
        tax_rate=tax_rate,
        tax_amount=tax_amount,
        total=total,
        currency=currency,
    )


def parse_csv(content: str) -> InvoiceData:
    """Parse a CSV invoice, auto-detecting key-value vs tabular format.

    Key-value: first row is 'field,value' — used for INV-1006.
    Tabular: first row is a proper header row — used for INV-1007, INV-1015.
    """
    reader = csv.reader(StringIO(content))
    rows = [row for row in reader if any(cell.strip() for cell in row)]

    if not rows:
        return InvoiceData(invoice_number="", vendor="", total=0.0)

    if _is_key_value_csv(rows):
        return _parse_csv_key_value(rows)
    return _parse_csv_tabular(rows)


# ---------------------------------------------------------------------------
# XML parser
# ---------------------------------------------------------------------------

def parse_xml(content: str) -> InvoiceData:
    """Parse an XML invoice into InvoiceData.

    Handles the INV-1014 structure:
        <invoice>
          <header>invoice_number, vendor, date, due_date, currency</header>
          <line_items><item>name, quantity, unit_price</item></line_items>
          <totals>subtotal, tax_rate, tax_amount, total</totals>
          <payment_terms>...</payment_terms>
        </invoice>
    """
    root = ET.fromstring(content)

    def get_text(parent: ET.Element, tag: str) -> Optional[str]:
        el = parent.find(tag)
        if el is not None and el.text:
            return el.text.strip()
        return None

    header = root.find("header") or root

    invoice_number = get_text(header, "invoice_number") or ""
    vendor = get_text(header, "vendor") or ""
    date_str = get_text(header, "date")
    due_date_str = get_text(header, "due_date")
    currency = get_text(header, "currency") or "USD"
    payment_terms = get_text(root, "payment_terms")

    line_items: list[LineItem] = []
    items_el = root.find("line_items")
    if items_el is not None:
        for item_el in items_el.findall("item"):
            item_name = normalize_item_name(get_text(item_el, "name") or "")
            qty = _safe_float(get_text(item_el, "quantity")) or 0.0
            unit_price = _safe_float(get_text(item_el, "unit_price")) or 0.0
            amount = _safe_float(get_text(item_el, "amount") or get_text(item_el, "line_total"))
            line_items.append(LineItem(
                item_name=item_name,
                quantity=qty,
                unit_price=unit_price,
                amount=amount,
            ))

    totals_el = root.find("totals") or root
    subtotal = _safe_float(get_text(totals_el, "subtotal"))
    tax_rate = _safe_float(get_text(totals_el, "tax_rate"))
    tax_amount = _safe_float(get_text(totals_el, "tax_amount"))
    total = _safe_float(get_text(totals_el, "total")) or 0.0

    return InvoiceData(
        invoice_number=invoice_number,
        vendor=vendor,
        date=normalize_date(date_str) if date_str else None,
        due_date=normalize_date(due_date_str) if due_date_str else None,
        line_items=line_items,
        subtotal=subtotal,
        tax_rate=tax_rate,
        tax_amount=tax_amount,
        total=total,
        currency=currency,
        payment_terms=payment_terms,
    )


# ---------------------------------------------------------------------------
# LLM-based text parser (unstructured invoices)
# ---------------------------------------------------------------------------

_LLM_PROMPT_TEMPLATE = """\
Extract invoice data from the text below and return ONLY a valid JSON object.

Expected JSON structure:
{{
  "invoice_number": "string — normalize to INV-XXXX format if possible",
  "vendor": "string — company name of the seller",
  "date": "YYYY-MM-DD or null — invoice issue date",
  "due_date": "YYYY-MM-DD or null — payment due date; use null if unparseable (e.g. 'yesterday')",
  "line_items": [
    {{
      "item_name": "string — canonical product name only",
      "quantity": number,
      "unit_price": number
    }}
  ],
  "subtotal": number or null,
  "tax_rate": number or null (e.g. 0.07 for 7%),
  "tax_amount": number or null,
  "total": number — final total amount due,
  "currency": "USD — default; use actual currency if stated (e.g. EUR)",
  "payment_terms": "string or null"
}}

Rules:
- Return ONLY the JSON object. No explanation, no markdown fences.
- Extract ALL physical product/goods line items present in the text.
- Do NOT include service charges as line items: shipping, handling, freight, delivery, or taxes are summary charges, not inventory line items.
- item_name: use the canonical product name ONLY — no parenthetical descriptions (e.g. "WidgetA" not "WidgetA (rush order)", "GadgetX" not "GadgetX - Expedited").
- Abbreviations like "Vndr" = Vendor, "Itms" = Items, "Pymnt" = Payment, "Amt" = Amount.
- If a field is absent or unparseable, use null (not a string "null").

Invoice text:
{text}
"""


def parse_text_with_llm(content: str, llm: Any) -> InvoiceData:
    """Parse unstructured invoice text using an LLM.

    Steps:
    1. Run normalize_text() to fix OCR artifacts (O->0, etc.)
    2. Send to LLM with a structured prompt requesting JSON output
    3. Strip any markdown code fences from LLM response
    4. Parse JSON and construct InvoiceData with normalization applied

    Args:
        content: Raw invoice text (may contain OCR artifacts, abbreviations)
        llm: A LangChain ChatModel instance (e.g. from get_llm())

    Returns:
        Validated InvoiceData Pydantic model
    """
    cleaned = normalize_text(content)
    prompt = _LLM_PROMPT_TEMPLATE.format(text=cleaned)

    response = invoke_with_retry(llm, prompt)
    raw = response.content if hasattr(response, "content") else str(response)

    # Strip markdown code fences if the LLM wraps the JSON in ```json ... ```
    raw = raw.strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```[a-z]*\n?", "", raw)
        raw = re.sub(r"\n?```$", "", raw.strip())

    data: dict = json.loads(raw)

    line_items: list[LineItem] = []
    for item in data.get("line_items", []):
        item_name = normalize_item_name(str(item.get("item_name") or ""))
        line_items.append(LineItem(
            item_name=item_name,
            quantity=float(item.get("quantity") or 0),
            unit_price=float(item.get("unit_price") or 0),
            amount=_safe_float(item.get("amount")),
        ))

    date_raw = data.get("date")
    due_date_raw = data.get("due_date")

    return InvoiceData(
        invoice_number=normalize_invoice_number(str(data.get("invoice_number") or "")),
        vendor=str(data.get("vendor") or ""),
        date=normalize_date(str(date_raw)) if date_raw else None,
        due_date=normalize_date(str(due_date_raw)) if due_date_raw else None,
        line_items=line_items,
        subtotal=_safe_float(data.get("subtotal")),
        tax_rate=_safe_float(data.get("tax_rate")),
        tax_amount=_safe_float(data.get("tax_amount")),
        total=_safe_float(data.get("total")) or 0.0,
        currency=str(data.get("currency") or "USD"),
        payment_terms=str(data.get("payment_terms")) if data.get("payment_terms") else None,
    )
