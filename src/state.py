from __future__ import annotations

from typing import Optional
from typing_extensions import TypedDict

from src.models import (
    ApprovalResult,
    InvoiceData,
    PaymentResult,
    ValidationResult,
)


class InvoiceState(TypedDict, total=False):
    file_path: str
    raw_content: str
    file_format: str
    invoice: Optional[InvoiceData]
    ingestion_issues: list[str]
    ingestion_confidence: float
    ingestion_attempts: int
    validation_result: Optional[ValidationResult]
    approval_result: Optional[ApprovalResult]
    payment_result: Optional[PaymentResult]
    status: str  # "pending" | "approved" | "rejected" | "error"
    audit_log: list[str]
