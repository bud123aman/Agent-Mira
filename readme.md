# AgentMira — Buyer Lead Intake Agent

A production-grade agentic pipeline that processes buyer real estate inquiries and generates actionable Lead Briefs for realtors. Designed to scale from 300 to millions of MLS listings without changing the architecture.

---

## Quick Start

### Prerequisites

1. **Python 3.11+**
2. **Ollama** — [install from ollama.ai](https://ollama.ai)
3. **Llama 3.2 model**:
   ```bash
   ollama pull llama3.2
   ```

### Setup

```bash
# 1. Clone and install dependencies
pip install -r requirements.txt

# 2. Add your data files
cp your_miami_mls_listings.csv data/miami_mls_listings.csv
cp your_sample_buyer_inquiries.json data/sample_buyer_inquiries.json

# 3. Run (first run builds indexes — takes ~2-3 minutes)
python -m src.main

# Output: 12 markdown files in briefs/
```

### Run Tests

```bash
pytest tests/ -v
```

---

## Architecture

The agent is a **four-stage pipeline** that cleanly separates concerns:

```
Buyer Inquiry (free text)
       │
       ▼
┌─────────────────────────────────┐
│  Stage 1: Security Scan         │
│  - Injection detection          │
│  - PII never enters pipeline    │
└──────────────┬──────────────────┘
               │
               ▼
┌─────────────────────────────────┐
│  Stage 2: Parser Agent          │
│  Model: Llama 3.2 3B (Ollama)  │
│  Output: BuyerIntent schema     │
│  - Hard constraints (price/beds)│
│  - Keywords (BM25 signals)      │
│  - Semantic query (vector)      │
│  - Meta flags (urgency, type)   │
└──────────────┬──────────────────┘
               │
               ▼
┌─────────────────────────────────┐
│  Stage 3: Hybrid Search         │
│  No LLM — pure retrieval        │
│                                 │
│  3a. Metadata pre-filter        │
│      (Qdrant: price/beds/status)│
│  3b. Dense search (cosine sim)  │
│  3c. BM25 sparse search         │
│  3d. Reciprocal Rank Fusion     │
│  Output: top-5 listings         │
└──────────────┬──────────────────┘
               │
               ▼
┌─────────────────────────────────┐
│  Stage 4: Synthesis Agent       │
│  Model: Llama 3.2 3B (Ollama)  │
│  Input: inquiry + top-5 only   │
│  Output: Markdown Lead Brief    │
└──────────────┬──────────────────┘
               │
               ▼
       briefs/{lead_id}.md
```

### Why this scales

The critical insight is that **LLMs never see raw MLS data**. The retrieval layer handles all the heavy filtering:

| Scale | MLS Size | What changes |
|-------|----------|--------------|
| Test | 300 listings | Qdrant in-memory or local |
| Mid | 50K listings | Qdrant local with HNSW tuning |
| Production | 1M+ listings | Qdrant Cloud / distributed |

The LLM cost (tokens, latency) is **constant regardless of MLS size** — it always sees at most 5 properties.

---

## Lead Routing Logic

The agent detects and routes 4 lead types differently:

| Lead Type | Detection | Handler |
|-----------|-----------|---------|
| `buyer_search` | Standard inquiry | Full pipeline → LLM brief |
| `impossible_budget` | Budget < market floor | Expectation-management brief (no LLM) |
| `negotiation` | Specific address + offer question | Consultation brief (no LLM) |
| `vague_inquiry` | 3+ missing critical fields | Discovery call brief (no LLM) |

---

## Security

Two-layer defense against prompt injection:

1. **Detection**: 15 regex patterns catch override attempts, PII exfiltration requests, role-hijacking
2. **Structural**: Owner PII (`owner_name`, `owner_phone`) is stripped at ETL ingestion — it never exists in the vector DB or any prompt, so even a successful injection cannot surface it

All security events are logged to `logs/security_events.jsonl`.

---

## Data Handling

### MLS CSV fields used:

| Field | Handling |
|-------|----------|
| `listing_id`, `address`, `neighborhood`, `city` | Required |
| `price` | Required — rows without price are skipped |
| `bedrooms`, `bathrooms` | Nullable — missing ≠ wrong, just unknown |
| `features` | Semicolon-delimited → array |
| `listing_status` | Normalized to: Active / Pending / Active Under Contract |
| `owner_name`, `owner_phone` | **Stripped at ingestion — never stored** |
| `description` | Primary semantic embedding signal |

### Buyer Inquiry JSON expected format:

```json
[
  {
    "lead_id": "LEAD-2026-001",
    "name": "Marcus Thompson",
    "email": "marcus@example.com",
    "phone": "305-555-0001",
    "channel": "Website Form",
    "received_at": "2026-06-19T09:15:00Z",
    "message": "I'm relocating to Miami for work..."
  }
]
```

Also accepts `{"leads": [...]}` or `{"inquiries": [...]}` wrapper formats.

---

## Command Line Options

```bash
python -m src.main [OPTIONS]

Options:
  --leads PATH          Buyer inquiries JSON (default: data/sample_buyer_inquiries.json)
  --csv PATH            MLS CSV file (default: data/miami_mls_listings.csv)
  --output DIR          Output directory (default: briefs/)
  --qdrant-path PATH    Qdrant DB path (default: ./qdrant_db)
  --rebuild-index       Force rebuild of vector + BM25 indexes
  --lead-id ID          Process only one lead (debugging)
  --debug               Enable debug logging
  --concurrency N       Max concurrent leads (default: 2)
```

---

## Lead Brief Format

Each brief is a Markdown file with:

```markdown
# Lead Brief — {Buyer Name} ({Lead ID})
*Received: {date} | Channel: {channel} | Priority: {priority}*

## Buyer Snapshot
[2-3 sentence summary]

## What They're Looking For
[Bullet list of requirements]

## Matched Properties
[Top 3-5 properties with specific match reasoning]

## Realtor Alerts
[Flags: budget gaps, urgency, missing info, cash buyers, etc.]

## Suggested Next Action
[One concrete sentence]
```

---

## Performance (M1 8GB Reference)

| Phase | Time |
|-------|------|
| ETL + embedding (300 listings, first run) | ~90-120s |
| ETL (subsequent runs, cached) | ~5s |
| Per-lead processing (parse + search + synthesis) | ~15-25s |
| 12 leads total (2 concurrent) | ~90-150s |

Memory peak: ~4.5-5.5GB (OS + Qdrant index + Llama 3.2 3B + embedder)

---

## Project Structure

```
agentmira/
├── README.md
├── requirements.txt
├── .env.example
├── data/
│   ├── miami_mls_listings.csv      # Your MLS data
│   ├── sample_buyer_inquiries.json # Your lead data
│   ├── bm25_index.pkl              # Generated by ETL
│   └── listings_store.json         # Generated by ETL
├── src/
│   ├── __init__.py
│   ├── models.py           # Pydantic schemas (BuyerIntent, MLSListing, etc.)
│   ├── security.py         # Injection detection + PII handling
│   ├── etl.py              # CSV → Qdrant + BM25
│   ├── parser_agent.py     # Stage 2: Llama 3.2 → BuyerIntent
│   ├── search.py           # Stage 3: hybrid retrieval
│   ├── synthesis_agent.py  # Stage 4: Llama 3.2 → Lead Brief
│   └── main.py             # Orchestration
├── briefs/
│   ├── 00_SUMMARY.md
│   ├── LEAD-2026-001.md
│   └── ...
├── logs/
│   ├── agent.log
│   └── security_events.jsonl
└── tests/
    ├── test_parser.py
    ├── test_search.py
    └── test_synthesis.py
```

---

## Known Limitations & Future Work

**Current limitations:**
- Llama 3.2 3B JSON adherence is ~90-95% reliable — retry logic handles failures but production would benefit from a larger model or structured output enforcement
- Embeddings are computed offline; live MLS changes require re-indexing
- BM25 alpha weight (0.65) is a reasonable default but should be tuned against realtor feedback

**Production additions (prioritized):**
1. **Delta ETL** — process only new/changed listings rather than full rebuild
2. **Realtor feedback loop** — thumbs up/down on briefs feeds into RRF alpha tuning
3. **Lead scoring** — rank leads 1-10 on intent strength, budget clarity, timeline, contact completeness
4. **SMS/email draft** — for vague/impossible leads, auto-draft an outreach message for missing info
5. **Live MLS API** — replace CSV with RETS/WebAPI feed
6. **Voice input** — Whisper transcription for WhatsApp voice messages (common in Miami market)