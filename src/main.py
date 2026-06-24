"""
AgentMira Buyer Lead Intake Agent — Main Orchestrator

Pipeline per lead:
  1. Security scan
  2. Parser Agent (Llama 3.2 3B) → BuyerIntent
  3. Hybrid Search (metadata filter + BM25 + dense vectors + RRF) → top-5 listings
  4. Synthesis Agent (Llama 3.2 3B) → Lead Brief markdown
  5. Write to briefs/{lead_id}.md

Concurrency: asyncio with semaphore to control Ollama load.
Note: Ollama calls are synchronous — we run them in a thread pool executor
to avoid blocking the event loop.
"""

from __future__ import annotations
import argparse
import asyncio
import json
import logging
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from src.etl import run_etl, get_market_floor
from src.models import BuyerLead, LeadBrief
from src.parser_agent import parse_buyer_intent
from src.search import HybridSearchEngine
from src.synthesis_agent import synthesize_brief

def setup_logging(debug: bool = False) -> None:
    level = logging.DEBUG if debug else logging.INFO
    fmt = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    logging.basicConfig(
        level=level,
        format=fmt,
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler("logs/agent.log"),
        ],
    )
   
    logging.getLogger("sentence_transformers").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("qdrant_client").setLevel(logging.WARNING)


logger = logging.getLogger(__name__)

MAX_CONCURRENT = 2   



def process_lead_sync(
    lead: BuyerLead,
    search_engine: HybridSearchEngine,
) -> LeadBrief:
    """
    Synchronous lead processing pipeline.
    Called from async context via run_in_executor.
    """
    t_start = time.time()
    logger.info(f"[{lead.lead_id}] Starting: {lead.display_name}")

    intent, processing_notes = parse_buyer_intent(lead.message, lead.lead_id)
    logger.info(
        f"[{lead.lead_id}] Parsed → "
        f"budget=${intent.max_price}, "
        f"beds={intent.min_bedrooms}, "
        f"neighborhoods={intent.neighborhoods}, "
        f"lead_type={intent.lead_type.value}, "
        f"urgency={intent.urgency.value}"
    )

    ranked_listings, search_diagnostics = search_engine.search(intent, lead.lead_id)
    logger.info(
        f"[{lead.lead_id}] Search → {len(ranked_listings)} results "
        f"| diagnostics: {search_diagnostics}"
    )

    brief_md = synthesize_brief(
        lead=lead,
        intent=intent,
        ranked_listings=ranked_listings,
        search_diagnostics=search_diagnostics,
        processing_notes=processing_notes,
    )

    elapsed = time.time() - t_start
    logger.info(f"[{lead.lead_id}] Complete in {elapsed:.1f}s")

    return LeadBrief(
        lead_id=lead.lead_id,
        buyer_name=lead.display_name,
        intent=intent,
        ranked_listings=ranked_listings,
        brief_markdown=brief_md,
        processing_notes=processing_notes,
    )


async def process_all_leads(
    leads: list[BuyerLead],
    search_engine: HybridSearchEngine,
    output_dir: Path,
    max_concurrent: int = MAX_CONCURRENT,
) -> list[LeadBrief]:
    """Process all leads concurrently with semaphore throttling."""

    semaphore = asyncio.Semaphore(max_concurrent)
    loop = asyncio.get_event_loop()
    executor = ThreadPoolExecutor(max_workers=max_concurrent)

    async def process_with_semaphore(lead: BuyerLead) -> LeadBrief:
        async with semaphore:
            brief = await loop.run_in_executor(
                executor,
                process_lead_sync,
                lead,
                search_engine,
            )
   
            out_path = output_dir / f"{lead.lead_id}.md"
            out_path.write_text(brief.brief_markdown, encoding="utf-8")
            logger.info(f"[{lead.lead_id}] Brief written → {out_path}")
            return brief

    tasks = [process_with_semaphore(lead) for lead in leads]
    results = await asyncio.gather(*tasks, return_exceptions=True)

    briefs = []
    for lead, result in zip(leads, results):
        if isinstance(result, Exception):
            logger.error(f"[{lead.lead_id}] FAILED: {result}")
            
            error_brief = (
                f"# Lead Brief — {lead.display_name} ({lead.lead_id})\n\n"
                f"**Processing failed:** {str(result)}\n\n"
                f"**Original message:**\n{lead.message}\n"
            )
            out_path = output_dir / f"{lead.lead_id}.md"
            out_path.write_text(error_brief, encoding="utf-8")
        else:
            briefs.append(result)

    executor.shutdown(wait=False)
    return briefs


def write_summary(briefs: list[LeadBrief], output_dir: Path) -> None:
    """Write a summary index of all generated briefs."""
    lines = [
        "# AgentMira — Lead Brief Summary",
        f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"Total briefs: {len(briefs)}",
        "",
        "| Lead ID | Buyer | Type | Urgency | Budget | Matches |",
        "|---------|-------|------|---------|--------|---------|",
    ]

    for b in sorted(briefs, key=lambda x: x.lead_id):
        intent = b.intent
        budget = f"${intent.max_price:,}" if intent.max_price else "—"
        matches = len(b.ranked_listings)
        lines.append(
            f"| {b.lead_id} | {b.buyer_name} | {intent.lead_type.value} | "
            f"{intent.urgency.value} | {budget} | {matches} |"
        )

    lines += [
        "",
        "## Notes",
        "- Each brief is in `briefs/{lead_id}.md`",
        "- Impossible budget leads have 0 matches by design",
        "- Negotiation leads are routed to consultation template",
        "- Security events logged in `logs/security_events.jsonl`",
    ]

    summary_path = output_dir / "00_SUMMARY.md"
    summary_path.write_text("\n".join(lines), encoding="utf-8")
    logger.info(f"Summary written → {summary_path}")


def main():
    parser = argparse.ArgumentParser(
        description="AgentMira Buyer Lead Intake Agent"
    )
    parser.add_argument(
        "--leads",
        default="data/sample_buyer_inquiries.json",
        help="Path to buyer inquiries JSON file",
    )
    parser.add_argument(
        "--csv",
        default="data/miami_mls_listings.csv",
        help="Path to MLS listings CSV",
    )
    parser.add_argument(
        "--output",
        default="briefs",
        help="Output directory for Lead Briefs",
    )
    parser.add_argument(
        "--qdrant-path",
        default="./qdrant_db",
        help="Path for persistent Qdrant DB",
    )
    parser.add_argument(
        "--rebuild-index",
        action="store_true",
        help="Force rebuild of Qdrant + BM25 indexes",
    )
    parser.add_argument(
        "--lead-id",
        help="Process only a specific lead ID (for debugging)",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug logging",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=MAX_CONCURRENT,
        help=f"Max concurrent leads (default: {MAX_CONCURRENT})",
    )

    args = parser.parse_args()

    Path("logs").mkdir(exist_ok=True)
    setup_logging(debug=args.debug)

    output_dir = Path(args.output)
    output_dir.mkdir(exist_ok=True)

    t_total = time.time()
    logger.info("=" * 60)
    logger.info("AgentMira Buyer Lead Intake Agent — Starting")
    logger.info("=" * 60)

    logger.info("Step 1/3: ETL — Loading MLS data into indexes...")
    qdrant_client, bm25_index, listings = run_etl(
        csv_path=args.csv,
        qdrant_path=args.qdrant_path,
        force_rebuild=args.rebuild_index,
    )
    logger.info(f"Loaded {len(listings)} listings. Market floor: ${get_market_floor(listings):,}")

    logger.info("Step 2/3: Initializing hybrid search engine...")
    search_engine = HybridSearchEngine(
        qdrant_client=qdrant_client,
        bm25_index=bm25_index,
        listings=listings,
    )

    leads_path = Path(args.leads)
    with open(leads_path, encoding="utf-8") as f:
        raw_leads = json.load(f)

    if isinstance(raw_leads, dict):
        raw_leads = raw_leads.get("leads", raw_leads.get("inquiries", []))

    leads = [BuyerLead(**r) for r in raw_leads]

    if args.lead_id:
        leads = [l for l in leads if l.lead_id == args.lead_id]
        if not leads:
            logger.error(f"Lead ID '{args.lead_id}' not found")
            sys.exit(1)

    logger.info(f"Step 3/3: Processing {len(leads)} leads...")

    briefs = asyncio.run(
        process_all_leads(
            leads=leads,
            search_engine=search_engine,
            output_dir=output_dir,
            max_concurrent=args.concurrency,
        )
    )

    write_summary(briefs, output_dir)

    elapsed_total = time.time() - t_total
    logger.info("=" * 60)
    logger.info(
        f"Done. {len(briefs)}/{len(leads)} leads processed successfully "
        f"in {elapsed_total:.1f}s "
        f"({elapsed_total/len(leads):.1f}s avg per lead)"
    )
    logger.info(f"Briefs written to: {output_dir.resolve()}")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()