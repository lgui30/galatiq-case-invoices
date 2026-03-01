"""
LangGraph StateGraph wiring for the invoice processing pipeline.

Pipeline:
    START -> read_file -> ingest -> [route_after_ingestion]
        -> validate -> [route_after_validation]
        -> approve  -> [route_after_approval]
        -> pay      -> END
        -> reject   -> END

Conditional routing is handled by pure Python functions that inspect state.
No supervisor agent — the graph IS the orchestration.
"""
from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from src.nodes.approve import approve
from src.nodes.ingest import ingest
from src.nodes.pay import pay, reject
from src.nodes.read_file import read_file
from src.nodes.validate import validate
from src.state import InvoiceState


# ---------------------------------------------------------------------------
# Conditional edge routing functions
# ---------------------------------------------------------------------------


def route_after_ingestion(state: InvoiceState) -> str:
    """Route after the ingest node.

    Returns:
        'reject'   — status=='error' (parse failure or max retries exceeded)
        'ingest'   — ingestion_issues present but attempts < 2 (LLM retry)
        'validate' — ingestion succeeded (no issues)
    """
    if state.get("status") == "error":
        return "reject"
    if state.get("ingestion_issues"):
        # Still have issues but no error status -> retry (LLM first attempt)
        return "ingest"
    return "validate"


def route_after_validation(state: InvoiceState) -> str:
    """Route after the validate node.

    Returns:
        'reject'  — validation_result has HARD_FAIL flags (passed==False)
        'approve' — validation passed
    """
    vr = state.get("validation_result")
    if vr is None or not vr.passed:
        return "reject"
    return "approve"


def route_after_approval(state: InvoiceState) -> str:
    """Route after the approve node.

    Returns:
        'reject' — decision=='REJECTED' or approval_result missing
        'pay'    — decision=='APPROVED'
    """
    ar = state.get("approval_result")
    if ar is None or ar.decision == "REJECTED":
        return "reject"
    return "pay"


# ---------------------------------------------------------------------------
# Graph builder
# ---------------------------------------------------------------------------


def build_graph():
    """Build and compile the invoice processing StateGraph.

    Returns:
        CompiledStateGraph ready for invocation.
    """
    builder = StateGraph(InvoiceState)

    # Register nodes
    builder.add_node("read_file", read_file)
    builder.add_node("ingest", ingest)
    builder.add_node("validate", validate)
    builder.add_node("approve", approve)
    builder.add_node("pay", pay)
    builder.add_node("reject", reject)

    # Linear edges
    builder.add_edge(START, "read_file")
    builder.add_edge("read_file", "ingest")

    # Conditional edges
    builder.add_conditional_edges(
        "ingest",
        route_after_ingestion,
        {
            "reject": "reject",
            "ingest": "ingest",
            "validate": "validate",
        },
    )
    builder.add_conditional_edges(
        "validate",
        route_after_validation,
        {
            "reject": "reject",
            "approve": "approve",
        },
    )
    builder.add_conditional_edges(
        "approve",
        route_after_approval,
        {
            "reject": "reject",
            "pay": "pay",
        },
    )

    # Terminal edges
    builder.add_edge("pay", END)
    builder.add_edge("reject", END)

    return builder.compile()
