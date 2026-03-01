# Acme Corp Invoice Processing System

**Multi-agent AI pipeline that automates invoice processing** — from messy PDFs to validated payments — using LangGraph, Grok/GPT (with offline fallback), and Streamlit.

Built for a PE-backed manufacturing firm losing $2M/year on manual invoice processing: 30% error rate, 5-day delays, zero audit trail.

## Architecture

```mermaid
graph LR
    A[📄 Invoice File] --> B[read_file]
    B --> C[ingest]
    C -->|retry| C
    C -->|parse failure| G[reject]
    C --> D[validate]
    D -->|HARD_FAIL| G
    D --> E[approve]
    E -->|REJECTED| G
    E --> F[pay]
    F --> H[✅ APPROVED]
    G --> I[❌ REJECTED]

    style B fill:#e3f2fd
    style C fill:#fff3e0
    style D fill:#fce4ec
    style E fill:#f3e5f5
    style F fill:#e8f5e9
    style G fill:#ffcdd2
```

| Stage | Type | Description |
|-------|------|-------------|
| **read_file** | Deterministic | Reads file, detects format (TXT/JSON/CSV/XML/PDF) |
| **ingest** | LLM + Deterministic | Dispatches to format-specific parser; LLM for unstructured text |
| **validate** | Deterministic | Inventory checks, stock aggregation, arithmetic, currency |
| **approve** | LLM + Deterministic | Fraud heuristics → 3-round LLM reflection (Prosecute → Defend → Judge) |
| **pay / reject** | Deterministic | Mock payment execution or structured rejection logging |

## Quick Start

```bash
# Clone and setup
git clone <repo-url>
cd galatiq-case-invoices
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Set API key — copy .env.example and fill in your keys
cp .env.example .env
# Then edit .env with your real keys (Grok preferred, OpenAI fallback)
# ⚠️  NEVER commit real API keys to version control.
#
# Optional offline mode:
# If no API keys are set, the system uses a built-in LocalMockLLM
# so txt/pdf flows can still run end-to-end without internet access.

# Run single invoice
python3 main.py --invoice_path=data/invoices/invoice_1001.txt

# Run batch (all 17 invoices)
python3 main.py --batch=data/invoices/

# Reset duplicate tracking for a clean demo run
python3 main.py --batch=data/invoices/ --reset-duplicates

# JSON output
python3 main.py --batch=data/invoices/ --format=json

# Launch Streamlit dashboard
streamlit run app.py

# Run tests
pytest tests/ -v

# If your global pytest plugins conflict with local pins:
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest tests/ -v
```

## Design Decisions

### Why LangGraph (not CrewAI/AutoGen)?

LangGraph gives us a **StateGraph with conditional edges** — the graph IS the orchestration. No supervisor agent overhead, no multi-turn chat complexity. Each node is a pure function that reads state and returns a partial update. Conditional edge functions handle routing (retry on parse failure, reject on HARD_FAIL, etc.). This maps perfectly to a pipeline where the routing logic is deterministic but the processing may involve LLM calls.

### Why no supervisor agent?

Supervisor agents add latency, token cost, and a failure mode (the supervisor itself can hallucinate routing decisions). Our pipeline has a fixed, well-defined flow with clear branching conditions. Conditional edges in LangGraph handle this natively — it's simpler, faster, and more predictable.

### Why 3-round reflection (Prosecute → Defend → Judge)?

A single LLM call for approval tends to either rubber-stamp everything or reject everything based on minor concerns. The adversarial structure forces thorough consideration:
1. **Prosecute**: Finds every possible reason to reject (data integrity, vendor risk, policy violations)
2. **Defend**: Argues for legitimate business need, vendor relationships, proportionality
3. **Judge**: Weighs both sides with binding rules (currency mismatch → reject, clean invoice → approve)

Post-LLM deterministic overrides ensure correctness for unambiguous cases while preserving the LLM reasoning for audit.

### Why stock_exceeded = HARD_FAIL?

You can't ship what you don't have. Stock exceeded isn't a "maybe" — it's a physical constraint. Making it a WARNING would let invoices through to approval where an LLM might decide to approve them anyway, leading to fulfillment failures downstream. HARD_FAIL stops the pipeline immediately.

### Why deterministic overrides after LLM reflection?

LLMs can be inconsistent — the same invoice might be approved in one run and rejected in the next. For clear-cut cases (zero flags = approve, currency mismatch = reject, arithmetic discrepancy ≤$500 = approve), deterministic rules override the LLM while preserving its reasoning for the audit trail.

## Invoice Test Matrix

All 17 test invoices (16 unique + 1 revised) produce correct results:

| Invoice | Format | Expected | Key Challenge |
|---------|--------|----------|---------------|
| INV-1001 | TXT | ✅ APPROVED | Clean happy path |
| INV-1002 | TXT | ❌ REJECTED (validation) | GadgetX qty 20 > stock 5 |
| INV-1003 | TXT | ❌ REJECTED (approval) | Fraud: "Fraudster LLC", URGENT, >$50K — auto-reject |
| INV-1004 | JSON | ✅ APPROVED | Clean structured JSON |
| INV-1004_R1 | JSON | ✅ APPROVED | Revision — flags duplicate, still approves |
| INV-1005 | JSON | ❌ REJECTED (validation) | GadgetX qty 8 > stock 5 |
| INV-1006 | CSV | ✅ APPROVED | Key-value CSV format |
| INV-1007 | CSV | ❌ REJECTED (validation) | WidgetA 20>15, WidgetB 15>10 |
| INV-1008 | TXT | ❌ REJECTED (validation) | SuperGizmo, MegaSprocket not in DB |
| INV-1009 | JSON | ❌ REJECTED (validation) | Negative qty, empty vendor |
| INV-1010 | TXT | ✅ APPROVED | Aggregate WidgetA (8+4=12) < 15 stock |
| INV-1011 | TXT | ✅ APPROVED | Clean text from PDF companion |
| INV-1012 | TXT | ✅ APPROVED | OCR artifacts ("2O26" → "2026", "Widget A" → "WidgetA") |
| INV-1013 | JSON | ❌ REJECTED (validation) | Aggregate stock exceeded + $50 math error |
| INV-1014 | XML | ❌ REJECTED (approval) | EUR currency mismatch |
| INV-1015 | CSV | ✅ APPROVED | Tabular CSV, all within stock |
| INV-1016 | JSON | ❌ REJECTED (validation) | WidgetC not in inventory |

## Testing

```bash
# Full suite
pytest tests/ -v

# Unit tests only
pytest tests/ -v --ignore=tests/test_integration.py

# Integration tests (all 17 invoices parameterized)
pytest tests/test_integration.py -v
```

**Test coverage includes:**
- Parsers: JSON, CSV (key-value + tabular), XML, LLM-text
- Normalizer: OCR cleanup (O→0), date formats, item names, invoice numbers
- Inventory: exact match, fuzzy match (threshold 0.9), unknown items
- Arithmetic: discrepancy detection, $50 catch, tax computation
- Fraud heuristics: vendor keywords, urgency markers, unparseable dates, high value
- Approval: auto-reject, 3-round reflection, deterministic overrides
- Integration: all 17 invoices end-to-end with mocked LLM

## Business Impact

| Metric | Before | After |
|--------|--------|-------|
| Error rate | 30% | Automated detection of all test traps |
| Processing time | 5 days | Seconds (batch of 17 invoices) |
| Approval bottleneck | Email chains to VP | Automated 3-round reflection with audit trail |
| Visibility | None | Streamlit dashboard with real-time status |
| Fraud detection | Manual | Deterministic heuristics catch known patterns |
| Audit trail | None | Full pipeline logging per invoice |

## Future Work

- **Stronger OCR extraction**: improve fallback parsing quality for noisy scanned PDFs
- **Stock deduction**: Decrement inventory after approved payment
- **LangSmith tracing**: Production observability for LLM calls
- **Human-in-the-loop**: Streamlit approval workflow for NEEDS_REVIEW decisions
- **Webhook notifications**: Alert stakeholders on rejection or high-risk approvals
- **Historical analytics**: Track approval rates, vendor patterns, seasonal trends
