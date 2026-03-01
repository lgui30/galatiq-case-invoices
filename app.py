"""
Streamlit Dashboard for Acme Corp Invoice Processing Pipeline.

Run: streamlit run app.py

Views:
  1. Process Invoice — live pipeline visualization with st.status()
  2. Batch Run       — dashboard with metrics, charts, results table
  3. Architecture    — pipeline diagram and design decisions
"""
from __future__ import annotations

import tempfile
import traceback
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from src.db.setup import reset_processed_invoices, setup_database
from src.graph import build_graph
from src.models import MatchType, Severity
from src.state import InvoiceState

# ---------------------------------------------------------------------------
# Page config & minimal CSS
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Acme Corp Invoice Processor",
    page_icon=":receipt:",
    layout="wide",
)

st.markdown("""
<style>
.block-container { padding-top: 1.5rem; max-width: 1100px; }
.outcome-banner {
    padding: 1.2rem 1.5rem;
    border-radius: 12px;
    text-align: center;
    font-size: 1.3rem;
    font-weight: 700;
    margin: 0.5rem 0 1rem;
}
.outcome-approved {
    background: #065f46;
    color: #d1fae5;
    border: 1px solid #10b981;
}
.outcome-rejected {
    background: #7f1d1d;
    color: #fecaca;
    border: 1px solid #ef4444;
}
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

INVOICES_DIR = Path("data/invoices")
PIPELINE_STAGES = ["read_file", "ingest", "validate", "approve", "pay", "reject"]
STAGE_LABELS = {
    "read_file": "Read File",
    "ingest": "Parse & Extract",
    "validate": "Validate",
    "approve": "Approve",
    "pay": "Payment",
    "reject": "Rejection",
}

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def get_sample_invoices() -> List[str]:
    """Return sorted list of sample invoice filenames."""
    if not INVOICES_DIR.exists():
        return []
    return sorted(f.name for f in INVOICES_DIR.iterdir() if f.is_file())


def format_currency(amount: Optional[float]) -> str:
    if amount is None:
        return "N/A"
    return f"${amount:,.2f}"


def run_pipeline(file_path: str) -> Dict[str, Any]:
    """Run a single invoice through the pipeline, returning final state."""
    setup_database()
    graph = build_graph()
    state = {"file_path": file_path}
    result = graph.invoke(state)
    return result


def stream_pipeline(file_path: str):
    """Stream pipeline execution, yielding (node_name, state) tuples."""
    setup_database()
    graph = build_graph()
    state = {"file_path": file_path}
    for event in graph.stream(state):
        for node_name, node_state in event.items():
            yield node_name, node_state


# ---------------------------------------------------------------------------
# View 1: Process Invoice
# ---------------------------------------------------------------------------


def render_process_invoice():
    """Single invoice pipeline visualization."""

    # --- Invoice selection ---
    st.subheader("Select an Invoice")
    samples = get_sample_invoices()

    col_upload, col_or, col_sample = st.columns([3, 0.5, 3])
    with col_upload:
        uploaded = st.file_uploader(
            "Upload a file", type=["txt", "json", "csv", "xml", "pdf"]
        )
    with col_or:
        st.markdown("<br><br>", unsafe_allow_html=True)
        st.markdown("**or**")
    with col_sample:
        sample_choice = st.selectbox(
            "Pick a sample invoice",
            options=[""] + samples,
            format_func=lambda x: "Choose..." if x == "" else x,
        )

    # Determine file path
    file_path = None
    if uploaded is not None:
        tmp = tempfile.NamedTemporaryFile(
            delete=False, suffix=Path(uploaded.name).suffix
        )
        tmp.write(uploaded.getvalue())
        tmp.close()
        file_path = tmp.name
    elif sample_choice:
        file_path = str(INVOICES_DIR / sample_choice)

    if not file_path:
        st.info("Select or upload an invoice to begin processing.")
        return

    st.divider()

    # --- Progress bar ---
    progress_bar = st.progress(0, text="Starting pipeline...")

    # Stage ordering for progress tracking
    stage_order = ["read_file", "ingest", "validate", "approve"]
    terminal_stages = {"pay", "reject"}
    total_steps = len(stage_order) + 1  # +1 for terminal stage
    completed_steps = 0

    # Accumulate full state across streaming events
    full_state: Dict[str, Any] = {"file_path": file_path}

    # --- Stream through pipeline stages ---
    status_containers: Dict[str, Any] = {}

    for node_name, node_state in stream_pipeline(file_path):
        # Merge node_state into full_state
        full_state.update(node_state)

        # Update progress
        completed_steps += 1
        progress_pct = min(completed_steps / total_steps, 1.0)
        progress_bar.progress(
            progress_pct, text=f"Completed: {STAGE_LABELS.get(node_name, node_name)}"
        )

        # Skip duplicate ingest re-entries in progress counting
        # but still render the stage

        # --- Render each stage ---
        label = STAGE_LABELS.get(node_name, node_name)

        if node_name == "read_file":
            with st.status(f"Stage 1: {label}", state="complete", expanded=False) as s:
                fmt = full_state.get("file_format", "unknown").upper()
                raw = full_state.get("raw_content", "")
                c1, c2 = st.columns(2)
                c1.metric("Format", fmt)
                c2.metric("Size", f"{len(raw)} chars")
                with st.expander("Raw content preview"):
                    st.code(raw[:2000], language=None)

        elif node_name == "ingest":
            inv = full_state.get("invoice")
            issues = full_state.get("ingestion_issues", [])
            attempt = full_state.get("ingestion_attempts", 0)

            if inv is not None and not issues:
                with st.status(
                    f"Stage 2: {label}", state="complete", expanded=False
                ):
                    c1, c2, c3 = st.columns(3)
                    c1.metric("Invoice #", inv.invoice_number)
                    c2.metric("Vendor", inv.vendor)
                    c3.metric("Total", format_currency(inv.total))

                    if inv.line_items:
                        items_data = []
                        for li in inv.line_items:
                            items_data.append({
                                "Item": li.item_name,
                                "Qty": li.quantity,
                                "Unit Price": format_currency(li.unit_price),
                                "Amount": format_currency(li.amount),
                            })
                        st.dataframe(items_data, use_container_width=True)

                    extra_cols = st.columns(4)
                    if inv.date:
                        extra_cols[0].metric("Date", inv.date)
                    if inv.currency:
                        extra_cols[1].metric("Currency", inv.currency)
                    if inv.tax_amount is not None:
                        extra_cols[2].metric("Tax", format_currency(inv.tax_amount))
                    if inv.payment_terms:
                        extra_cols[3].metric("Terms", inv.payment_terms)
            elif issues:
                with st.status(
                    f"Stage 2: {label} (attempt {attempt})",
                    state="running",
                    expanded=True,
                ):
                    for issue in issues:
                        st.warning(issue)

        elif node_name == "validate":
            vr = full_state.get("validation_result")
            if vr is not None:
                vr_state = "complete" if vr.passed else "error"
                with st.status(
                    f"Stage 3: {label}", state=vr_state, expanded=not vr.passed
                ):
                    if vr.passed:
                        st.success(
                            f"Validation PASSED  |  {len(vr.flags)} flag(s)"
                        )
                    else:
                        st.error(
                            f"Validation FAILED  |  {len(vr.flags)} flag(s)"
                        )

                    # Flags
                    for flag in vr.flags:
                        sev = flag.severity
                        if sev == Severity.HARD_FAIL:
                            st.error(f"**{flag.category}**: {flag.message}")
                        elif sev == Severity.WARNING:
                            st.warning(f"**{flag.category}**: {flag.message}")
                        else:
                            st.info(f"**{flag.category}**: {flag.message}")

                    # Inventory matches
                    if vr.item_matches:
                        st.markdown("**Inventory Matches**")
                        match_data = []
                        for m in vr.item_matches:
                            score = (
                                f"{m.similarity_score:.2f}"
                                if m.similarity_score is not None
                                else "-"
                            )
                            match_data.append({
                                "Item": m.item_name,
                                "Matched To": m.matched_to or "-",
                                "Match Type": m.match_type.value,
                                "Score": score,
                            })
                        st.dataframe(match_data, use_container_width=True)

                    # Arithmetic check
                    ac = vr.arithmetic_check
                    if ac is not None:
                        st.markdown("**Arithmetic Check**")
                        ac1, ac2, ac3 = st.columns(3)
                        ac1.metric("Computed Total", format_currency(ac.computed_total))
                        ac2.metric("Claimed Total", format_currency(ac.claimed_total))
                        ac3.metric(
                            "Discrepancy",
                            format_currency(ac.discrepancy),
                            delta=None if ac.matches else "MISMATCH",
                            delta_color="off" if ac.matches else "inverse",
                        )

        elif node_name == "approve":
            ar = full_state.get("approval_result")
            if ar is not None:
                ar_state = "complete" if ar.decision == "APPROVED" else "error"
                with st.status(
                    f"Stage 4: {label}", state=ar_state, expanded=False
                ):
                    c1, c2 = st.columns(2)
                    source = getattr(ar, "decision_source", None)
                    if source == "deterministic":
                        path = "Deterministic"
                    elif source == "auto_reject":
                        path = "Auto-Reject"
                    elif source == "llm":
                        path = "LLM"
                    else:
                        path = "Deterministic" if ar.rules_applied else "LLM"
                    c1.metric("Decision Path", path)
                    c2.metric("Risk Score", f"{ar.risk_score:.2f}")

                    if ar.rules_applied:
                        st.info(
                            "Rules applied: " + ", ".join(ar.rules_applied)
                        )

                    if ar.auto_rejected:
                        st.error("Auto-rejected by deterministic rules")

                    # LLM reasoning (only if LLM path)
                    if ar.prosecution_argument or ar.defense_argument:
                        rc1, rc2, rc3 = st.columns(3)
                        with rc1:
                            st.markdown("**Prosecution**")
                            st.caption(ar.prosecution_argument or "N/A")
                        with rc2:
                            st.markdown("**Defense**")
                            st.caption(ar.defense_argument or "N/A")
                        with rc3:
                            st.markdown("**Final Reasoning**")
                            st.caption(ar.final_reasoning or "N/A")

        elif node_name in terminal_stages:
            pr = full_state.get("payment_result")
            if pr is not None:
                if pr.status == "paid":
                    with st.status(
                        f"Stage 5: Payment", state="complete", expanded=True
                    ):
                        st.markdown(
                            f'<div class="outcome-banner outcome-approved">'
                            f"APPROVED &mdash; {format_currency(pr.amount)} "
                            f"&rarr; {pr.vendor}</div>",
                            unsafe_allow_html=True,
                        )
                else:
                    reason = pr.rejection_reason or "No reason provided"
                    stage = pr.rejection_stage or ""
                    with st.status(
                        f"Stage 5: Rejection", state="error", expanded=True
                    ):
                        st.markdown(
                            f'<div class="outcome-banner outcome-rejected">'
                            f"REJECTED &mdash; {pr.vendor}</div>",
                            unsafe_allow_html=True,
                        )
                        st.markdown(f"**Reason:** {reason}")
                        if stage:
                            st.markdown(f"**Failed at:** {stage}")

    progress_bar.progress(1.0, text="Pipeline complete")

    # --- Audit log ---
    audit = full_state.get("audit_log", [])
    if audit:
        with st.expander("Audit Log"):
            for entry in audit:
                st.text(entry)


# ---------------------------------------------------------------------------
# View 2: Batch Run
# ---------------------------------------------------------------------------


def _extract_result(fpath: Path, state: Dict[str, Any]) -> Dict[str, Any]:
    """Extract a flat result dict from pipeline state."""
    inv = state.get("invoice")
    pr = state.get("payment_result")
    vr = state.get("validation_result")
    ar = state.get("approval_result")
    return {
        "file": fpath.name,
        "invoice_number": inv.invoice_number if inv else "N/A",
        "vendor": inv.vendor if inv else "N/A",
        "total": inv.total if inv else 0.0,
        "currency": inv.currency if inv else "USD",
        "status": pr.status if pr else state.get("status", "error"),
        "rejection_reason": pr.rejection_reason if pr else None,
        "rejection_stage": pr.rejection_stage if pr else None,
        "flag_count": len(vr.flags) if vr else 0,
        "flags": vr.flags if vr else [],
        "format": state.get("file_format", "unknown"),
        "risk_score": ar.risk_score if ar else None,
        "decision_path": (
            {
                "deterministic": "Deterministic",
                "auto_reject": "Auto-Reject",
                "llm": "LLM",
            }.get(getattr(ar, "decision_source", ""), "Deterministic" if ar.rules_applied else "LLM")
        ) if ar else "N/A",
        "raw_content": state.get("raw_content", ""),
        "state": state,
    }


def _render_batch_metrics(
    results: List[Dict[str, Any]], total_files: int
) -> None:
    """Render the 4 summary metric cards."""
    processed = len(results)
    approved = sum(1 for r in results if r["status"] == "paid")
    rejected = sum(1 for r in results if r["status"] in ("rejected", "error"))
    approved_total = sum(r["total"] for r in results if r["status"] == "paid")
    rate = (approved / processed * 100) if processed > 0 else 0

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Processed", f"{processed} / {total_files}")
    m2.metric("Approved", approved, delta=format_currency(approved_total))
    m3.metric("Rejected", rejected)
    m4.metric("Approval Rate", f"{rate:.0f}%")


def _render_batch_charts(results: List[Dict[str, Any]]) -> None:
    """Render Plotly charts for completed batch results."""
    import plotly.express as px

    chart1, chart2 = st.columns(2)

    with chart1:
        st.markdown("**Outcomes**")
        outcome_counts = Counter(
            "Approved" if r["status"] == "paid" else "Rejected"
            for r in results
        )
        fig1 = px.pie(
            names=list(outcome_counts.keys()),
            values=list(outcome_counts.values()),
            color=list(outcome_counts.keys()),
            color_discrete_map={"Approved": "#10b981", "Rejected": "#ef4444"},
            hole=0.45,
        )
        fig1.update_layout(
            margin=dict(t=20, b=20, l=20, r=20),
            height=280,
            showlegend=True,
            legend=dict(
                orientation="h", yanchor="bottom", y=-0.15, x=0.5, xanchor="center"
            ),
        )
        st.plotly_chart(fig1, use_container_width=True)

    with chart2:
        st.markdown("**Rejection Stages**")
        rejection_stages = [
            r.get("rejection_stage", "unknown") or "unknown"
            for r in results
            if r["status"] in ("rejected", "error")
        ]
        if rejection_stages:
            stage_counts = Counter(rejection_stages)
            fig2 = px.bar(
                x=list(stage_counts.keys()),
                y=list(stage_counts.values()),
                color_discrete_sequence=["#ef4444"],
                labels={"x": "Stage", "y": "Count"},
            )
            fig2.update_layout(
                margin=dict(t=20, b=20, l=20, r=20), height=280, showlegend=False
            )
            st.plotly_chart(fig2, use_container_width=True)
        else:
            st.success("No rejections!")

    chart3, chart4 = st.columns(2)

    with chart3:
        st.markdown("**File Formats**")
        fmt_counts = Counter(r["format"].upper() for r in results)
        fig3 = px.bar(
            x=list(fmt_counts.keys()),
            y=list(fmt_counts.values()),
            color_discrete_sequence=["#6366f1"],
            labels={"x": "Format", "y": "Count"},
        )
        fig3.update_layout(
            margin=dict(t=20, b=20, l=20, r=20), height=260, showlegend=False
        )
        st.plotly_chart(fig3, use_container_width=True)

    with chart4:
        st.markdown("**Flag Frequency**")
        all_flags = [f.category for r in results for f in r["flags"]]
        if all_flags:
            flag_counts = Counter(all_flags)
            fig4 = px.bar(
                x=list(flag_counts.keys()),
                y=list(flag_counts.values()),
                color_discrete_sequence=["#f59e0b"],
                labels={"x": "Category", "y": "Count"},
            )
            fig4.update_layout(
                margin=dict(t=20, b=20, l=20, r=20), height=260, showlegend=False
            )
            st.plotly_chart(fig4, use_container_width=True)
        else:
            st.info("No flags raised across any invoices.")


def _render_batch_table(results: List[Dict[str, Any]]) -> None:
    """Render the results dataframe."""
    table_data = []
    for r in results:
        status_label = "Approved" if r["status"] == "paid" else "Rejected"
        reason = ""
        if status_label == "Rejected":
            reason = r.get("rejection_reason") or ""
        table_data.append({
            "File": r["file"],
            "Invoice #": r["invoice_number"],
            "Vendor": r["vendor"],
            "Total": format_currency(r["total"]),
            "Status": status_label,
            "Reason": reason,
            "Flags": r["flag_count"],
            "Path": r["decision_path"],
        })
    st.dataframe(table_data, use_container_width=True)


def _render_batch_details(results: List[Dict[str, Any]]) -> None:
    """Render expandable detail cards per invoice."""
    for r in results:
        status_word = "APPROVED" if r["status"] == "paid" else "REJECTED"
        label = f'{r["file"]}  —  {r["invoice_number"]}  —  {status_word}'

        with st.expander(label):
            dc1, dc2, dc3 = st.columns(3)
            dc1.metric("Vendor", r["vendor"])
            dc2.metric("Total", format_currency(r["total"]))
            dc3.metric("Currency", r["currency"])

            if r["risk_score"] is not None:
                dc4, dc5 = st.columns(2)
                dc4.metric("Risk Score", f'{r["risk_score"]:.2f}')
                dc5.metric("Decision Path", r["decision_path"])

            if r["rejection_reason"]:
                st.error(f'**Reason:** {r["rejection_reason"]}')
            if r["rejection_stage"]:
                st.caption(f'Failed at: {r["rejection_stage"]}')

            for flag in r["flags"]:
                sev = flag.severity
                if sev == Severity.HARD_FAIL:
                    st.error(f"**{flag.category}**: {flag.message}")
                elif sev == Severity.WARNING:
                    st.warning(f"**{flag.category}**: {flag.message}")
                else:
                    st.info(f"**{flag.category}**: {flag.message}")

            # Error traceback
            tb = r.get("traceback", "")
            if tb:
                with st.expander("Error Traceback"):
                    st.code(tb, language="python")

            # Embedded source file
            raw = r.get("raw_content", "")
            if raw:
                fmt = r["format"].lower()
                lang_map = {
                    "json": "json",
                    "xml": "xml",
                    "csv": "text",
                    "txt": "text",
                }
                lang = lang_map.get(fmt, "text")
                with st.expander("Source File"):
                    st.code(raw[:3000], language=lang)

            audit = r["state"].get("audit_log", [])
            if audit:
                with st.expander("Audit Log"):
                    for entry in audit:
                        st.text(entry)


def render_batch_run():
    """Batch processing dashboard with live-updating metrics."""

    # --- Directory input in sidebar-style row ---
    col_dir, col_btn = st.columns([4, 1])
    with col_dir:
        dir_path = st.text_input(
            "Invoice directory",
            value=str(INVOICES_DIR),
            key="batch_dir",
            label_visibility="collapsed",
            placeholder="Path to invoice directory...",
        )
    with col_btn:
        run_btn = st.button("Run Batch", type="primary", use_container_width=True)

    # --- Validate directory & show preview ---
    inv_dir = Path(dir_path)
    if not inv_dir.exists() or not inv_dir.is_dir():
        st.warning(f"Directory not found: `{dir_path}`")
        return

    files = sorted(
        f
        for f in inv_dir.iterdir()
        if f.is_file() and f.suffix in {".txt", ".json", ".csv", ".xml", ".pdf"}
    )
    if not files:
        st.warning("No invoice files found in directory.")
        return

    # Pre-run preview: show what's queued
    if not run_btn:
        st.divider()
        fmt_counts = Counter(f.suffix.lstrip(".").upper() for f in files)
        fmt_summary = ", ".join(f"{cnt} {fmt}" for fmt, cnt in sorted(fmt_counts.items()))

        p1, p2 = st.columns(2)
        p1.metric("Invoices Ready", len(files))
        p2.metric("Formats", fmt_summary)

        st.caption("Click **Run Batch** to process all invoices.")
        return

    # --- Processing with live dashboard ---
    setup_database()
    reset_processed_invoices()

    st.divider()

    # Live-updating placeholders
    metrics_slot = st.empty()
    progress_bar = st.progress(0, text="Starting...")
    feed_container = st.container()

    results: List[Dict[str, Any]] = []

    for i, fpath in enumerate(files):
        progress_bar.progress(
            (i + 1) / len(files),
            text=f"Processing {fpath.name}  ({i + 1}/{len(files)})",
        )

        try:
            state = run_pipeline(str(fpath))
            result = _extract_result(fpath, state)
        except Exception as e:
            tb = traceback.format_exc()
            result = {
                "file": fpath.name,
                "invoice_number": "ERROR",
                "vendor": "ERROR",
                "total": 0.0,
                "currency": "USD",
                "status": "error",
                "rejection_reason": f"{type(e).__name__}: {e}",
                "rejection_stage": "pipeline",
                "flag_count": 0,
                "flags": [],
                "format": "unknown",
                "risk_score": None,
                "decision_path": "N/A",
                "raw_content": "",
                "state": {},
                "traceback": tb,
            }

        results.append(result)

        # Live-update metrics
        with metrics_slot.container():
            _render_batch_metrics(results, len(files))

        # Live feed: show each result as it completes
        with feed_container:
            is_approved = result["status"] == "paid"
            icon = "white_check_mark" if is_approved else "x"
            reason_part = ""
            if not is_approved and result.get("rejection_reason"):
                reason_part = f" — *{result['rejection_reason']}*"
            st.markdown(
                f":{icon}: **{result['file']}** — "
                f"{result['invoice_number']} — "
                f"{result['vendor']} — "
                f"{format_currency(result['total'])} — "
                f"{'Approved' if is_approved else 'Rejected'}"
                f"{reason_part}"
            )

    progress_bar.progress(1.0, text="Batch complete!")

    # --- Final dashboard: charts + table + details ---
    st.divider()
    _render_batch_charts(results)

    st.divider()
    st.markdown("### Results")
    _render_batch_table(results)

    st.divider()
    st.markdown("### Invoice Details")
    _render_batch_details(results)


# ---------------------------------------------------------------------------
# View 3: Architecture
# ---------------------------------------------------------------------------


def render_architecture():
    """Architecture overview with Graphviz diagrams and design decisions."""

    # --- Main pipeline graph ---
    st.graphviz_chart("""
    digraph pipeline {
        rankdir=LR
        bgcolor="transparent"
        node [shape=box style="rounded,filled" fontname="Helvetica" fontsize=11 margin="0.2,0.1"]
        edge [fontname="Helvetica" fontsize=9]

        start [label="START" shape=circle width=0.4 fixedsize=true fillcolor="#94a3b8" fontcolor=white fontsize=8]
        read  [label="Read File" fillcolor="#dbeafe" color="#3b82f6"]
        parse [label="Parse &\\nExtract" fillcolor="#dbeafe" color="#3b82f6"]
        val   [label="Validate" fillcolor="#fef3c7" color="#f59e0b"]
        app   [label="Approve" fillcolor="#fef3c7" color="#f59e0b"]
        pay   [label="Pay" fillcolor="#d1fae5" color="#10b981"]
        rej   [label="Reject" fillcolor="#fecaca" color="#ef4444"]

        start -> read
        read  -> parse
        parse -> parse [label="retry\\n(issues)" style=dashed color="#6366f1" fontcolor="#6366f1"]
        parse -> val   [label="ok"]
        parse -> rej   [label="error" color="#ef4444" fontcolor="#ef4444"]
        val   -> app
        val   -> rej   [label="HARD_FAIL" color="#ef4444" fontcolor="#ef4444"]
        app   -> pay   [label="APPROVED" color="#10b981" fontcolor="#10b981"]
        app   -> rej   [label="REJECTED" color="#ef4444" fontcolor="#ef4444"]
    }
    """, use_container_width=True)

    st.divider()

    # --- Per-stage detail cards with mini diagrams ---
    st.markdown("### Pipeline Stages")

    # Stage 1: Read File
    with st.expander("1. Read File", expanded=False):
        col_graph, col_desc = st.columns([1, 1])
        with col_graph:
            st.graphviz_chart("""
            digraph read {
                rankdir=TB
                bgcolor="transparent"
                node [shape=box style="rounded,filled" fontname="Helvetica" fontsize=10 margin="0.15,0.08"]
                edge [fontname="Helvetica" fontsize=8]

                input  [label="File on disk" fillcolor="#f1f5f9" color="#94a3b8"]
                detect [label="Detect format\\n(TXT/JSON/CSV/XML/PDF)" fillcolor="#dbeafe" color="#3b82f6"]
                read   [label="Read raw content" fillcolor="#dbeafe" color="#3b82f6"]
                out    [label="raw_content\\nfile_format" fillcolor="#d1fae5" color="#10b981" shape=note]

                input -> detect -> read -> out
            }
            """)
        with col_desc:
            st.markdown(
                "Reads raw content from disk. Format from file extension: "
                "**TXT**, **JSON**, **CSV**, **XML**, **PDF**.\n\n"
                "For PDF: prefers a `.txt` companion file; else extracts text "
                "via pdfplumber.\n\n"
                "**Outputs:** `raw_content`, `file_format`"
            )

    # Stage 2: Parse & Extract
    with st.expander("2. Parse & Extract", expanded=False):
        col_graph, col_desc = st.columns([1, 1])
        with col_graph:
            st.graphviz_chart("""
            digraph parse {
                rankdir=TB
                bgcolor="transparent"
                node [shape=box style="rounded,filled" fontname="Helvetica" fontsize=10 margin="0.15,0.08"]
                edge [fontname="Helvetica" fontsize=8]

                raw    [label="raw_content" fillcolor="#f1f5f9" color="#94a3b8" shape=note]
                route  [label="Format router" fillcolor="#ede9fe" color="#8b5cf6" shape=diamond]
                json   [label="JSON parser" fillcolor="#dbeafe" color="#3b82f6"]
                csv    [label="CSV parser" fillcolor="#dbeafe" color="#3b82f6"]
                xml    [label="XML parser" fillcolor="#dbeafe" color="#3b82f6"]
                llm    [label="LLM extractor\\n(TXT/PDF)" fillcolor="#fef3c7" color="#f59e0b"]
                inv    [label="InvoiceData" fillcolor="#d1fae5" color="#10b981" shape=note]
                retry  [label="Retry with LLM" fillcolor="#fecaca" color="#ef4444"]

                raw   -> route
                route -> json  [label="json"]
                route -> csv   [label="csv"]
                route -> xml   [label="xml"]
                route -> llm   [label="txt/pdf"]
                json  -> inv
                csv   -> inv
                xml   -> inv
                llm   -> inv
                inv   -> retry [label="issues?" style=dashed]
                retry -> llm   [style=dashed label="attempt 2"]
            }
            """)
        with col_desc:
            st.markdown(
                "Extracts structured invoice data from raw content.\n\n"
                "- **Deterministic parsers** for JSON, CSV, XML — fail immediately on "
                "missing critical fields (no retry)\n"
                "- **LLM extraction** for free-text and PDF "
                "(xAI/OpenAI if configured, local mock fallback if no keys)\n"
                "- **Retry loop**: for txt/pdf only, if missing critical fields "
                "(invoice_number, line_items), retries once with a correction hint\n\n"
                "**Outputs:** `InvoiceData` (invoice number, vendor, "
                "line items, total, currency, etc.)"
            )

    # Stage 3: Validate
    with st.expander("3. Validate", expanded=False):
        col_graph, col_desc = st.columns([1, 1])
        with col_graph:
            st.graphviz_chart("""
            digraph validate {
                rankdir=TB
                bgcolor="transparent"
                node [shape=box style="rounded,filled" fontname="Helvetica" fontsize=10 margin="0.15,0.08"]
                edge [fontname="Helvetica" fontsize=8]

                inv   [label="InvoiceData" fillcolor="#f1f5f9" color="#94a3b8" shape=note]
                vendor [label="Empty vendor check" fillcolor="#dbeafe" color="#3b82f6"]
                negq  [label="Negative quantity check" fillcolor="#dbeafe" color="#3b82f6"]
                arith [label="Arithmetic check\\nsum(lines) = total?" fillcolor="#dbeafe" color="#3b82f6"]
                match [label="Inventory matching\\nexact + fuzzy (0.9)" fillcolor="#dbeafe" color="#3b82f6"]
                stock [label="Stock level check\\nqty <= available?" fillcolor="#dbeafe" color="#3b82f6"]
                curr  [label="Currency check\\nUSD only" fillcolor="#dbeafe" color="#3b82f6"]
                dup   [label="Duplicate detection\\ninvoice number" fillcolor="#dbeafe" color="#3b82f6"]
                flags [label="Flags\\nHARD_FAIL / WARNING / INFO" fillcolor="#fef3c7" color="#f59e0b" shape=note]

                inv   -> vendor
                inv   -> negq
                inv   -> arith
                inv   -> match
                inv   -> stock
                inv   -> curr
                inv   -> dup
                vendor -> flags
                negq  -> flags
                arith -> flags
                match -> flags
                stock -> flags
                curr  -> flags
                dup   -> flags
            }
            """)
        with col_desc:
            st.markdown(
                "Runs 7 business rule checks:\n\n"
                "| Check | Failure Level |\n"
                "|-------|---------------|\n"
                "| Empty vendor | **HARD_FAIL** |\n"
                "| Negative quantity | **HARD_FAIL** |\n"
                "| Unknown inventory item | **HARD_FAIL** |\n"
                "| Stock exceeded (>0 stock) | **HARD_FAIL** |\n"
                "| Zero-stock known item | WARNING |\n"
                "| Non-USD currency | WARNING |\n"
                "| Arithmetic mismatch (any) | WARNING |\n"
                "| Duplicate invoice (invoice #) | WARNING |\n\n"
                "Any **HARD_FAIL** flag routes directly to Reject."
            )

    # Stage 4: Approve
    with st.expander("4. Approve", expanded=False):
        col_graph, col_desc = st.columns([1, 1])
        with col_graph:
            st.graphviz_chart("""
            digraph approve {
                rankdir=TB
                bgcolor="transparent"
                node [shape=box style="rounded,filled" fontname="Helvetica" fontsize=10 margin="0.15,0.08"]
                edge [fontname="Helvetica" fontsize=8]

                flags  [label="ValidationResult\\n+ flags" fillcolor="#f1f5f9" color="#94a3b8" shape=note]
                fraud  [label="Fraud heuristics" fillcolor="#ede9fe" color="#8b5cf6"]
                route  [label="Decision router" fillcolor="#ede9fe" color="#8b5cf6" shape=diamond]
                fraud_rej [label="Auto-reject\\n(2+ indicators)" fillcolor="#fecaca" color="#ef4444"]
                curr   [label="Auto-reject\\n(currency)" fillcolor="#fecaca" color="#ef4444"]
                clean  [label="Auto-approve\\n(0 flags, 0 fraud)" fillcolor="#d1fae5" color="#10b981"]
                minor  [label="Auto-approve\\n(minor warnings only)" fillcolor="#d1fae5" color="#10b981"]
                pros   [label="Prosecution" fillcolor="#fef3c7" color="#f59e0b"]
                def_   [label="Defense" fillcolor="#fef3c7" color="#f59e0b"]
                judge  [label="Judge" fillcolor="#fef3c7" color="#f59e0b"]
                out    [label="ApprovalResult" fillcolor="#d1fae5" color="#10b981" shape=note]

                flags -> fraud
                fraud -> route
                route -> fraud_rej [label="2+ fraud"]
                route -> curr  [label="currency"]
                route -> clean [label="0 flags"]
                route -> minor [label="minor only"]
                route -> pros  [label="ambiguous"]
                pros  -> def_  [label="r2"]
                def_  -> judge [label="r3"]
                judge -> out
                fraud_rej -> out
                curr -> out
                clean -> out
                minor -> out
            }
            """)
        with col_desc:
            st.markdown(
                "**1. Fraud heuristics** (no LLM): 2+ indicators → auto-reject. "
                "Indicators: suspicious vendor name, urgency language, unparseable "
                "due date, total > $50K.\n\n"
                "**2. Deterministic rules** (no LLM):\n"
                "- Currency mismatch → auto-reject\n"
                "- 0 flags + 0 fraud → auto-approve\n"
                "- Only minor warnings (arithmetic_mismatch, duplicate_invoice) + "
                "0–1 fraud → auto-approve\n\n"
                "**3. LLM reflection** (ambiguous cases): Prosecution → Defense → "
                "Judge. Post-LLM override: currency mismatch always forces REJECT."
            )

    # Stage 5: Pay / Reject
    with st.expander("5. Pay / Reject", expanded=False):
        col_graph, col_desc = st.columns([1, 1])
        with col_graph:
            st.graphviz_chart("""
            digraph terminal {
                rankdir=TB
                bgcolor="transparent"
                node [shape=box style="rounded,filled" fontname="Helvetica" fontsize=10 margin="0.15,0.08"]
                edge [fontname="Helvetica" fontsize=8]

                decision [label="ApprovalResult" fillcolor="#f1f5f9" color="#94a3b8" shape=note]
                pay      [label="Record payment\\nvendor + amount" fillcolor="#d1fae5" color="#10b981"]
                reject   [label="Record rejection\\nreason + stage" fillcolor="#fecaca" color="#ef4444"]
                result   [label="PaymentResult\\n(audit trail)" fillcolor="#e2e8f0" color="#64748b" shape=note]

                decision -> pay    [label="APPROVED"]
                decision -> reject [label="REJECTED"]
                pay    -> result
                reject -> result
            }
            """)
        with col_desc:
            st.markdown(
                "Terminal nodes that produce the final `PaymentResult`:\n\n"
                "- **Pay**: reached only when approve returns APPROVED. Records "
                "vendor, amount, marks as `paid`.\n"
                "- **Reject**: reached from ingestion (parse error), validation "
                "(HARD_FAIL), or approval (REJECTED). Inspects state to determine "
                "stage and build reason. Marks as `rejected`.\n\n"
                "Both write to the audit log for compliance tracking."
            )

    st.divider()
    st.markdown("### Design Decisions")

    decisions = [
        (
            "Why LangGraph?",
            "LangGraph provides a declarative state graph with conditional routing, "
            "built-in streaming, and state persistence. The graph IS the orchestration - "
            "no supervisor agent needed. Each node is a pure function that reads and "
            "writes to a shared TypedDict state.",
        ),
        (
            "No Supervisor Agent",
            "The pipeline is deterministic by design. Conditional edges handle all routing "
            "decisions based on state inspection. This is simpler, faster, and more "
            "predictable than a supervisor LLM deciding what to do next.",
        ),
        (
            "3-Round Adversarial Reflection",
            "For ambiguous invoices, the LLM runs a prosecution/defense/judge pattern. "
            "This catches edge cases that simple threshold-based rules miss, while the "
            "structured debate format produces explainable reasoning for auditors.",
        ),
        (
            "stock_exceeded as HARD_FAIL",
            "If an invoice requests more items than available in inventory, it's a "
            "HARD_FAIL that bypasses LLM approval entirely. This is a business rule, "
            "not a judgment call - no amount of reasoning should override stock limits. "
            "A known item with exactly zero stock is treated as a warning "
            "(`zero_stock_item`) so approval heuristics can still evaluate suspicious cases.",
        ),
        (
            "Deterministic Overrides",
            "Post-LLM deterministic rules ensure consistent outcomes: clean invoices "
            "always approve, currency mismatches always reject, and only minor warning "
            "categories (arithmetic_mismatch, duplicate_invoice) auto-approve. These "
            "overrides run after the LLM so they can correct any LLM inconsistencies.",
        ),
    ]

    for title, description in decisions:
        with st.expander(title, expanded=False):
            st.markdown(description)


# ---------------------------------------------------------------------------
# Main: Sidebar + routing
# ---------------------------------------------------------------------------


def main():
    with st.sidebar:
        st.title("Acme Corp")
        st.caption("Invoice Processing Pipeline")
        st.divider()

        mode = st.radio(
            "Navigation",
            options=[
                "Process Invoice",
                "Batch Run",
                "Architecture",
            ],
            captions=[
                "Run a single invoice through the pipeline",
                "Process a directory and view analytics",
                "How the pipeline works",
            ],
            label_visibility="collapsed",
        )

    if mode == "Process Invoice":
        st.title("Process Invoice")
        render_process_invoice()
    elif mode == "Batch Run":
        st.title("Batch Dashboard")
        render_batch_run()
    else:
        st.title("How It Works")
        render_architecture()


if __name__ == "__main__":
    main()
