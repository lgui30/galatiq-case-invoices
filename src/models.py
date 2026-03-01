from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class Severity(str, Enum):
    HARD_FAIL = "HARD_FAIL"
    WARNING = "WARNING"
    INFO = "INFO"


class MatchType(str, Enum):
    exact = "exact"
    fuzzy = "fuzzy"
    unknown = "unknown"


class LineItem(BaseModel):
    item_name: str
    quantity: float
    unit_price: float
    amount: Optional[float] = None
    note: Optional[str] = None


class InvoiceData(BaseModel):
    invoice_number: str
    vendor: str
    date: Optional[str] = None
    due_date: Optional[str] = None
    line_items: list[LineItem] = Field(default_factory=list)
    subtotal: Optional[float] = None
    tax_rate: Optional[float] = None
    tax_amount: Optional[float] = None
    total: float
    currency: str = "USD"
    payment_terms: Optional[str] = None
    notes: Optional[str] = None
    revision: Optional[str] = None


class Flag(BaseModel):
    severity: Severity
    category: str
    message: str
    field: Optional[str] = None
    details: Optional[str] = None


class ItemMatch(BaseModel):
    item_name: str
    matched_to: Optional[str] = None
    match_type: MatchType
    similarity_score: Optional[float] = None


class ArithmeticResult(BaseModel):
    computed_total: float
    claimed_total: float
    matches: bool
    discrepancy: float


class ValidationResult(BaseModel):
    passed: bool
    flags: list[Flag] = Field(default_factory=list)
    item_matches: list[ItemMatch] = Field(default_factory=list)
    aggregate_quantities: dict[str, float] = Field(default_factory=dict)
    arithmetic_check: Optional[ArithmeticResult] = None


class ApprovalResult(BaseModel):
    decision: str  # "APPROVED" | "REJECTED"
    prosecution_argument: str = ""
    defense_argument: str = ""
    final_reasoning: str = ""
    risk_score: float = 0.0
    auto_rejected: bool = False
    rules_applied: list[str] = Field(default_factory=list)
    decision_source: str = "deterministic"  # "deterministic" | "llm" | "auto_reject"


class PaymentResult(BaseModel):
    status: str  # "paid" | "rejected" | "error"
    vendor: str
    amount: float
    rejection_reason: Optional[str] = None
    rejection_stage: Optional[str] = None
