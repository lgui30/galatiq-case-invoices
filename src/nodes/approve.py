"""
approve node — fraud heuristics + deterministic rules + 3-round LLM reflection.

Flow:
  1. Run fraud heuristics (deterministic, no LLM)
  2. If 2+ indicators → auto-reject immediately (no LLM call)
  3. Check deterministic approval/rejection rules (no LLM call):
     - Currency mismatch → auto-reject
     - Zero flags + zero fraud → auto-approve
     - Only minor warnings + 0-1 fraud → auto-approve
  4. For ambiguous cases → 3-round LLM reflection:
       Round 1 (Prosecute): Argue FOR REJECTING
       Round 2 (Defend):    Argue FOR APPROVING
       Round 3 (Judge):     Make final decision (APPROVE or REJECT)
  5. Post-LLM deterministic overrides (safety net)
"""
from __future__ import annotations

from typing import Any, Optional

from src.models import ApprovalResult, Severity
from src.state import InvoiceState
from src.tools.llm import get_llm, invoke_with_retry
from src.tools.logger import get_logger

_log = get_logger("approve")

# ---------------------------------------------------------------------------
# Fraud heuristic constants
# ---------------------------------------------------------------------------

_SUSPICIOUS_VENDOR_KEYWORDS = ("fraudster", "fake", "test", "scam")
_URGENCY_MARKERS = (
    "urgent",
    "immediately",
    "wire transfer",
    "avoid penalties",
    "pay now",
    "asap",
)


# ---------------------------------------------------------------------------
# Fraud heuristic checks
# ---------------------------------------------------------------------------


def _check_fraud_indicators(state: InvoiceState) -> tuple[list[str], list[str]]:
    """Return (indicators_found, rules_applied).

    Fraud indicators (each counts as +1 toward the auto-reject threshold):
      1. Vendor name contains a suspicious keyword (fraudster/fake/test/scam)
      2. Raw content contains urgency language (URGENT, wire transfer, etc.)
      3. Due date is None (completely unparseable — e.g. 'yesterday')
      4. Invoice total > $50,000

    Note: Valid-but-past due dates are NOT flagged — many real invoices arrive
    after the due date.  Only an unparseable date (None) is suspicious.
    """
    invoice = state.get("invoice")
    raw_content = state.get("raw_content") or ""
    indicators: list[str] = []
    rules: list[str] = []

    if invoice is None:
        return indicators, rules

    # 1. Suspicious vendor name
    vendor_lower = invoice.vendor.lower()
    for keyword in _SUSPICIOUS_VENDOR_KEYWORDS:
        if keyword in vendor_lower:
            indicators.append(
                f"suspicious_vendor_name: '{invoice.vendor}' contains '{keyword}'"
            )
            break
    rules.append("fraud_check: vendor_name_suspicious")

    # 2. Urgency markers in raw content
    content_lower = raw_content.lower()
    for marker in _URGENCY_MARKERS:
        if marker in content_lower:
            indicators.append(f"urgency_language: '{marker}' detected in content")
            break
    rules.append("fraud_check: urgency_language_detected")

    # 3. Due date unparseable (None means normalize_date returned None)
    if invoice.due_date is None:
        indicators.append("unparseable_due_date: due_date is None/unparseable")
    rules.append("fraud_check: due_date_unparseable")

    # 4. Total > $50K
    if invoice.total > 50_000:
        indicators.append(
            f"high_value: total ${invoice.total} exceeds $50K threshold"
        )
    rules.append("fraud_check: total_exceeds_50k")

    return indicators, rules


# ---------------------------------------------------------------------------
# Risk score
# ---------------------------------------------------------------------------


def _compute_risk_score(
    fraud_indicators: list[str],
    warning_count: int,
    approved: bool,
) -> float:
    """Compute 0.0–1.0 risk score from fraud signals and validation warnings."""
    score = len(fraud_indicators) * 0.25 + warning_count * 0.1
    if not approved:
        score = min(1.0, score + 0.15)
    return min(1.0, round(score, 2))


# ---------------------------------------------------------------------------
# Deterministic approval/rejection rules
# ---------------------------------------------------------------------------

_MINOR_WARNING_CATEGORIES = {"arithmetic_mismatch", "duplicate_invoice"}


def _check_deterministic_outcome(
    fraud_indicators: list[str],
    warning_count: int,
    validation_result: Any,
) -> Optional[tuple[str, str]]:
    """Check if the outcome can be decided without calling the LLM.

    Returns:
        (decision, reason) if deterministic, or None if ambiguous.
    """
    has_currency_mismatch = False
    if validation_result:
        for flag in validation_result.flags:
            if flag.category == "currency_mismatch":
                has_currency_mismatch = True
                break

    # Rule A: currency mismatch → always reject
    if has_currency_mismatch:
        return ("REJECTED", "currency_mismatch: non-USD invoices cannot be processed")

    # Rule B: zero flags + zero fraud → must approve
    if warning_count == 0 and len(fraud_indicators) == 0:
        return ("APPROVED", "clean_invoice: no flags, no fraud indicators")

    # Rule C: only minor warnings + 0-1 fraud → approve
    # Arithmetic mismatches often come from shipping, handling, or discounts not
    # captured as line items. If no fraud indicators fired, arithmetic alone is
    # not reason to reject.
    if len(fraud_indicators) <= 1 and not has_currency_mismatch and validation_result:
        all_minor = all(
            f.category in _MINOR_WARNING_CATEGORIES
            for f in validation_result.flags
            if f.severity == Severity.WARNING
        )
        if all_minor:
            return ("APPROVED", "minor_warnings_only: all warnings within acceptable limits")

    return None


# ---------------------------------------------------------------------------
# Invoice summary helper
# ---------------------------------------------------------------------------


def _build_invoice_summary(state: InvoiceState) -> str:
    invoice = state.get("invoice")
    validation_result = state.get("validation_result")

    if invoice is None:
        return "No invoice data available."

    lines = [
        f"Invoice Number: {invoice.invoice_number}",
        f"Vendor: {invoice.vendor}",
        f"Date: {invoice.date}",
        f"Due Date: {invoice.due_date}",
        f"Currency: {invoice.currency}",
        f"Total: ${invoice.total}",
        f"Payment Terms: {invoice.payment_terms}",
        "Line Items:",
    ]
    for item in invoice.line_items:
        lines.append(
            f"  - {item.item_name}: qty={item.quantity}, unit_price=${item.unit_price}"
        )

    if validation_result:
        lines.append("\nValidation Flags:")
        for flag in validation_result.flags:
            lines.append(f"  [{flag.severity.value}] {flag.category}: {flag.message}")
        if not validation_result.flags:
            lines.append("  None")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 3-round LLM reflection loop
# ---------------------------------------------------------------------------


def _run_reflection_loop(state: InvoiceState) -> tuple[str, str, str, str]:
    """Execute Prosecute → Defend → Judge rounds.

    Returns:
        (prosecution_argument, defense_argument, final_reasoning, decision)
        where decision is "APPROVED" or "REJECTED".
    """
    llm = get_llm()
    summary = _build_invoice_summary(state)
    invoice = state.get("invoice")
    total = invoice.total if invoice else 0.0

    high_value_note = ""
    if total > 10_000:
        high_value_note = (
            f"\nNOTE: This invoice total (${total}) exceeds $10,000 and requires "
            "extra justification for approval."
        )

    # Round 1: Prosecute — argue FOR rejection
    prosecution_prompt = (
        "You are a financial auditor reviewing an invoice for approval.\n"
        "Your job in this round is to argue FOR REJECTING the invoice. "
        "Be thorough and list every concern.\n\n"
        f"Invoice details:\n{summary}"
        f"{high_value_note}\n\n"
        "List every reason why this invoice should be REJECTED. "
        "Consider: data integrity, business risk, vendor reputation, "
        "financial accuracy, policy violations."
    )
    prosecution: str = invoke_with_retry(llm, prosecution_prompt).content

    # Round 2: Defend — argue FOR approval
    defense_prompt = (
        "You are a procurement officer defending an invoice against rejection.\n"
        "Your job is to argue FOR APPROVING the invoice.\n\n"
        f"Invoice details:\n{summary}\n\n"
        f"Prosecution argument (what the auditor said):\n{prosecution}\n\n"
        "Argue FOR APPROVAL. Consider: legitimate business need, established "
        "vendor relationships, whether flags are minor warnings vs dealbreakers, "
        "business continuity."
    )
    defense: str = invoke_with_retry(llm, defense_prompt).content

    # Round 3: Judge — make final decision (structured JSON output)
    judge_prompt = (
        "You are a VP of Finance making the final approval decision on an invoice.\n\n"
        f"Invoice details:\n{summary}\n\n"
        f"Auditor's concerns (FOR REJECTION):\n{prosecution}\n\n"
        f"Procurement's defense (FOR APPROVAL):\n{defense}\n\n"
        "Apply these BINDING rules in order of priority:\n"
        "1. Currency mismatch (non-USD) → MUST REJECT: we cannot process non-USD "
        "payments under any circumstances\n"
        "2. Confirmed fraud indicator (suspicious vendor name, urgency language, "
        "unparseable due date, total >$50K) → MUST REJECT\n"
        "3. Total > $10K requires explicit business justification in your reasoning\n"
        "4. Minor arithmetic discrepancies ≤$500 (e.g. shipping excluded from line "
        "items) → SHOULD APPROVE with a note; do NOT reject for this alone\n"
        "5. CRITICAL DEFAULT RULE: If the validation system flagged ZERO issues (no "
        "HARD_FAILs, no WARNINGs shown above), you MUST output APPROVE. The auditor's "
        "hypothetical concerns above are arguments, not system-verified issues.\n"
        "6. If the only flags are WARNINGs (not HARD_FAILs), lean toward APPROVE "
        "unless rule 1 or 2 applies.\n\n"
        "You MUST respond with ONLY a valid JSON object (no markdown fences, no extra "
        "text). Use this exact schema:\n"
        '{"decision": "APPROVE" or "REJECT", "reasoning": "your explanation", '
        '"confidence": 0.0 to 1.0}\n'
    )
    judge_response: str = invoke_with_retry(llm, judge_prompt).content

    # Parse structured JSON decision
    decision = _parse_judge_decision(judge_response)

    return prosecution, defense, judge_response, decision


def _parse_judge_decision(judge_response: str) -> str:
    """Parse the judge's structured JSON decision.

    Expected format: {"decision": "APPROVE"|"REJECT", "reasoning": "...", "confidence": 0.N}

    Falls back to conservative REJECTED if JSON is malformed.
    """
    import json as _json
    import re as _re

    raw = judge_response.strip()
    # Strip markdown code fences if present
    if raw.startswith("```"):
        raw = _re.sub(r"^```[a-z]*\n?", "", raw)
        raw = _re.sub(r"\n?```$", "", raw.strip())

    try:
        data = _json.loads(raw)
        raw_decision = str(data.get("decision", "")).strip().upper()
        if raw_decision in ("APPROVE", "APPROVED"):
            return "APPROVED"
        if raw_decision in ("REJECT", "REJECTED"):
            return "REJECTED"
        # decision field present but unrecognized — conservative reject
        return "REJECTED"
    except (_json.JSONDecodeError, AttributeError, TypeError):
        # JSON parsing failed — try legacy first-line heuristic as last resort
        first_line = judge_response.strip().split("\n")[0].strip().upper()
        if "APPROVE" in first_line and "REJECT" not in first_line:
            return "APPROVED"
        if "REJECT" in first_line:
            return "REJECTED"
        # Cannot determine decision — conservative reject
        return "REJECTED"


# ---------------------------------------------------------------------------
# Main approval node
# ---------------------------------------------------------------------------


def approve(state: InvoiceState) -> dict[str, Any]:
    """Approval node: fraud heuristics + deterministic rules + LLM reflection.

    Args:
        state: InvoiceState with invoice and validation_result populated.

    Returns:
        Partial state dict updating approval_result and audit_log.
    """
    audit_log: list[str] = list(state.get("audit_log") or [])
    invoice = state.get("invoice")
    validation_result = state.get("validation_result")

    # Count WARNING flags reaching this node (HARD_FAILs filtered out by routing)
    warning_count = 0
    if validation_result:
        warning_count = sum(
            1 for f in validation_result.flags if f.severity == Severity.WARNING
        )

    # ------------------------------------------------------------------
    # 1. Fraud heuristics (deterministic — no LLM)
    # ------------------------------------------------------------------
    fraud_indicators, rules_applied = _check_fraud_indicators(state)
    auto_rejected = len(fraud_indicators) >= 2

    if auto_rejected:
        risk_score = _compute_risk_score(fraud_indicators, warning_count, approved=False)
        audit_log.append(
            f"Approval: Auto-rejected — {len(fraud_indicators)} fraud indicators: "
            + "; ".join(fraud_indicators)
        )
        result = ApprovalResult(
            decision="REJECTED",
            prosecution_argument="; ".join(fraud_indicators),
            defense_argument="",
            final_reasoning=(
                f"Auto-rejected: {len(fraud_indicators)} fraud indicator(s) detected. "
                "LLM reflection skipped."
            ),
            risk_score=min(1.0, risk_score),
            auto_rejected=True,
            rules_applied=rules_applied + ["auto_reject: 2_or_more_fraud_indicators"],
            decision_source="auto_reject",
        )
        return {"approval_result": result, "audit_log": audit_log}

    # ------------------------------------------------------------------
    # 2. Deterministic approval / rejection (no LLM needed)
    # ------------------------------------------------------------------
    det = _check_deterministic_outcome(fraud_indicators, warning_count, validation_result)
    if det is not None:
        decision, reason = det
        approved = decision == "APPROVED"
        risk_score = _compute_risk_score(fraud_indicators, warning_count, approved=approved)
        rules_applied_det = list(rules_applied) + [f"deterministic: {reason}"]

        if invoice and invoice.total > 10_000:
            rules_applied_det.append("approval_rule: >$10K_requires_justification")

        audit_log.append(
            f"Approval: Deterministic {decision} — {reason}. LLM reflection skipped."
        )

        result = ApprovalResult(
            decision=decision,
            prosecution_argument="",
            defense_argument="",
            final_reasoning=f"Deterministic decision: {reason}",
            risk_score=risk_score,
            auto_rejected=False,
            rules_applied=rules_applied_det,
            decision_source="deterministic",
        )
        return {"approval_result": result, "audit_log": audit_log}

    # ------------------------------------------------------------------
    # 3. 3-round LLM reflection (ambiguous cases)
    # ------------------------------------------------------------------
    audit_log.append(
        "Approval: Running 3-round LLM reflection (Prosecute → Defend → Judge)"
    )
    try:
        prosecution, defense, reasoning, decision = _run_reflection_loop(state)
    except Exception as exc:
        # LLM failure — conservatively reject
        audit_log.append(
            f"Approval: LLM reflection failed — {exc}. Defaulting to REJECTED."
        )
        result = ApprovalResult(
            decision="REJECTED",
            prosecution_argument="",
            defense_argument="",
            final_reasoning=f"LLM reflection failed: {exc}",
            risk_score=0.5,
            auto_rejected=False,
            rules_applied=rules_applied + ["llm_failure: conservative_reject"],
            decision_source="llm",
        )
        return {"approval_result": result, "audit_log": audit_log}

    # Build rules_applied list
    rules_applied_final = list(rules_applied) + ["llm_reflection: 3_round"]
    if invoice and invoice.total > 10_000:
        rules_applied_final.append("approval_rule: >$10K_requires_justification")

    has_currency_mismatch = False
    if validation_result:
        for flag in validation_result.flags:
            if flag.category == "currency_mismatch":
                has_currency_mismatch = True
                rules_applied_final.append("approval_rule: currency_mismatch_reject")
            elif flag.category == "arithmetic_mismatch":
                rules_applied_final.append("approval_rule: arithmetic_discrepancy_noted")

    # ------------------------------------------------------------------
    # 4. Post-LLM safety overrides (belt and suspenders)
    # ------------------------------------------------------------------
    llm_decision = decision

    if has_currency_mismatch:
        decision = "REJECTED"
        if llm_decision != "REJECTED":
            rules_applied_final.append("override: currency_mismatch_must_reject")
            audit_log.append("Approval: Override — currency mismatch forces REJECT")

    approved = decision == "APPROVED"
    risk_score = _compute_risk_score(fraud_indicators, warning_count, approved=approved)

    audit_log.append(f"Approval: LLM decision — {llm_decision}")
    if decision != llm_decision:
        audit_log.append(f"Approval: Final decision (after override) — {decision}")
    audit_log.append(
        f"Approval: Prosecution summary — {prosecution[:120].replace(chr(10), ' ')}..."
    )
    audit_log.append(
        f"Approval: Defense summary — {defense[:120].replace(chr(10), ' ')}..."
    )

    result = ApprovalResult(
        decision=decision,
        prosecution_argument=prosecution,
        defense_argument=defense,
        final_reasoning=reasoning,
        risk_score=risk_score,
        auto_rejected=False,
        rules_applied=rules_applied_final,
        decision_source="llm",
    )
    _log.info(
        "Approval complete",
        extra={
            "stage": "approve",
            "invoice_id": invoice.invoice_number if invoice else "N/A",
            "decision": decision,
            "decision_source": "llm",
            "risk_score": risk_score,
        },
    )
    return {"approval_result": result, "audit_log": audit_log}
