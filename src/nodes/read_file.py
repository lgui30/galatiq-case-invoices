"""
read_file node — reads the invoice file from disk and detects its format.

For PDF files, checks first if a .txt companion exists (preferred).
Sets raw_content and file_format in InvoiceState.
"""
from __future__ import annotations

import os
from typing import Any

from src.state import InvoiceState
from src.tools.logger import get_logger

_log = get_logger("read_file")


def read_file(state: InvoiceState) -> dict[str, Any]:
    """Read the invoice file and detect its format.

    Args:
        state: InvoiceState with file_path set.

    Returns:
        Partial state dict with raw_content, file_format, and updated audit_log.
    """
    file_path = state["file_path"]
    ext = os.path.splitext(file_path)[1].lower().lstrip(".")
    audit_log: list[str] = list(state.get("audit_log") or [])

    if ext == "pdf":
        # Prefer .txt companion file — real PDF parsing is a stretch goal
        txt_path = os.path.splitext(file_path)[0] + ".txt"
        if os.path.exists(txt_path):
            with open(txt_path, encoding="utf-8") as f:
                raw_content = f.read()
            file_format = "txt"
            audit_log.append(
                f"ReadFile: PDF companion .txt found — using {os.path.basename(txt_path)}"
            )
        else:
            # Fallback: try pdfplumber
            try:
                import pdfplumber  # type: ignore[import]

                with pdfplumber.open(file_path) as pdf:
                    pages = [page.extract_text() or "" for page in pdf.pages]
                raw_content = "\n".join(pages)
                audit_log.append(
                    f"ReadFile: Extracted text from PDF {os.path.basename(file_path)}"
                )
            except Exception as exc:
                raw_content = ""
                audit_log.append(
                    f"ReadFile: PDF extraction failed — {exc}"
                )
            file_format = "pdf"
    else:
        with open(file_path, encoding="utf-8") as f:
            raw_content = f.read()
        file_format = ext if ext in ("txt", "json", "csv", "xml") else "txt"
        audit_log.append(
            f"ReadFile: Loaded {os.path.basename(file_path)} as {file_format.upper()} format"
        )

    _log.info(
        "File read complete",
        extra={"stage": "read_file", "file": os.path.basename(file_path), "format": file_format},
    )
    return {
        "raw_content": raw_content,
        "file_format": file_format,
        "audit_log": audit_log,
    }
