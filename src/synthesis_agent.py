"""
Synthesis Agent — Stage 4

Improvements from real data analysis:
  - Priority logic includes is_cash_buyer (LEAD-009) and num_properties_sought (LEAD-012)
  - tone_flag drives realtor approach per lead (reassure/investor/luxury/family/standard)
  - Scarce inventory flag surfaces in Realtor Alerts
  - Hard keyword gaps (boat dock missing from results) explicitly called out
  - LEAD-007 accessibility: walkability explicitly flagged for manual verification
  - LEAD-011: 0 pet-friendly condos near Wynwood — honest scarcity brief
  - channel_display used (website_form → "Website Form")
  - 0-bedroom data quality issues surfaced in brief
"""

from __future__ import annotations
import logging
import time
from datetime import datetime

import ollama

from src.models import BuyerIntent, BuyerLead, RankedListing, LeadType, Urgency, ToneFlag

logger = logging.getLogger(__name__)
MODEL_NAME = "llama3.2:latest"


def compute_priority(lead: BuyerLead, intent: BuyerIntent, diagnostics: dict) -> str:
    """
    Priority logic informed by actual lead data.
    Cash buyers and multi-property investors are highest value.
    """
    if intent.is_cash_buyer:
        return "HIGH (Cash Buyer — Fast Close)"
    if intent.num_properties_sought and intent.num_properties_sought >= 2:
        return f"HIGH (Investor — {intent.num_properties_sought} Properties)"
    if intent.urgency == Urgency.URGENT:
        return "HIGH (Urgent Timeline)"
    if intent.buyer_type.value == "investor":
        return "HIGH (Investor Lead)"
    if not lead.has_contact:
        return "LOW (No Contact Info)"
    if diagnostics.get("scarce_inventory"):
        count = diagnostics.get("scarce_count", 0)
        return f"MEDIUM (Limited Inventory — {count} match{'es' if count != 1 else ''})"
    return "MEDIUM"


TONE_GUIDANCE = {
    ToneFlag.REASSURE: (
        "This buyer expressed nervousness — use a calm, reassuring tone. "
        "Explain the process simply. Don't overwhelm with options. "
        "Offer to walk them through each step."
    ),
    ToneFlag.INVESTOR: (
        "This is an investor. Lead with numbers: cap rate, rental yield, DOM. "
        "Skip lifestyle language. Be efficient and data-driven."
    ),
    ToneFlag.LUXURY: (
        "High-end buyer. White-glove service expected. "
        "Emphasize exclusivity, privacy, and premium features. "
        "Be responsive — luxury buyers expect immediate attention."
    ),
    ToneFlag.FAMILY: (
        "Family buyer. Lead with schools, neighborhood safety, space for kids. "
        "Mention community amenities. Acknowledge the complexity of a family move."
    ),
    ToneFlag.STANDARD: "",
}

def _format_date(received_at: str | None) -> str:
    if received_at:
        try:
            dt = datetime.fromisoformat(received_at.replace("Z", "+00:00"))
            return dt.strftime("%b %d, %Y %I:%M %p")
        except Exception:
            return received_at
    return datetime.now().strftime("%b %d, %Y")


def generate_impossible_brief(lead: BuyerLead, intent: BuyerIntent, diagnostics: dict) -> str:
    market_floor = diagnostics.get("market_floor", 320000)
    gap = diagnostics.get("budget_gap", 0)
    stated_budget = f"${intent.max_price:,}" if intent.max_price else "unstated"
    neighborhoods_str = ", ".join(intent.neighborhoods) if intent.neighborhoods else "Miami"
    property_desc = (
        (f"{intent.min_bedrooms}BR+ " if intent.min_bedrooms else "") +
        (" ".join(intent.property_types) if intent.property_types else "property")
    ).strip()

    reqs = []
    if intent.max_price:
        reqs.append(f"- Budget: {stated_budget}")
    if intent.min_bedrooms:
        reqs.append(f"- Bedrooms: {intent.min_bedrooms}+")
    if intent.neighborhoods:
        reqs.append(f"- Neighborhoods: {neighborhoods_str}")
    if intent.keywords:
        reqs.append(f"- Must-haves: {', '.join(intent.keywords)}")

    contact_alert = (
        "No contact info — cannot reach out proactively"
        if not lead.has_contact
        else f"Contact: {lead.buyer_email or ''} {lead.buyer_phone or ''}".strip()
    )
    next_action = (
        f"Call {lead.display_name} to explain Miami's current price floor (${market_floor:,}+). "
        f"Ask about pre-approval status and whether budget has any flexibility. "
        f"If budget is truly fixed at {stated_budget}, discuss what that range realistically provides."
        if lead.has_contact
        else "Wait for buyer to re-contact. If they return, immediately address the budget gap."
    )

    return f"""# Lead Brief — {lead.display_name} ({lead.lead_id})
*Received: {_format_date(lead.received_at)} | Channel: {lead.channel_display} | Priority: LOW (Budget Clarification Required)*

## Buyer Snapshot
{lead.display_name} is inquiring about a {property_desc} in {neighborhoods_str} with a stated budget of **{stated_budget}**. This budget is below the current market floor — **no matching properties exist in the MLS**. This lead requires a direct budget conversation before any search can proceed.

## What They're Looking For
{chr(10).join(reqs) if reqs else "- No specific requirements stated"}

## Matched Properties
**No matching properties found.**

The stated budget of **{stated_budget}** is **${gap:,} below** the cheapest available listing in the dataset (${market_floor:,}). This is not a gap that can be bridged by negotiation — it's a fundamental mismatch with current Miami pricing.

For context: at **{stated_budget}**, there are no Active or Available listings in the entire MLS dataset.

## Realtor Alerts
- **Budget is ${gap:,} below market floor** — this is not a negotiation gap, it's a market education issue
- {contact_alert}
- Buyer may be working from outdated pricing assumptions or national averages
- Unknown if buyer is pre-approved — financing clarity is the first step
- If budget is truly fixed, buyer may need to consider different markets

## Suggested Next Action
{next_action}"""


def generate_negotiation_brief(lead: BuyerLead, intent: BuyerIntent) -> str:
    address = intent.specific_address_mentioned or "Address mentioned in inquiry"
    msg_summary = lead.message[:500] + ("..." if len(lead.message) > 500 else "")

    alerts = []
    if intent.injection_detected:
        alerts.append("- Message contained anomalous/injection content — review original before calling")
    if not lead.has_contact:
        alerts.append("- No contact info provided")
    alerts_str = "\n".join(alerts) if alerts else "- No additional flags"

    # Check if address is 1820 Bay Road (known from data)
    mls_note = ""
    if "1820 bay road" in (intent.specific_address_mentioned or "").lower():
        mls_note = "\n**MLS Note:** 1820 Bay Road is listed at $1,250,000 (Active). A $950K offer represents a 24% discount from ask — aggressive but not unprecedented for motivated sellers."

    return f"""# Lead Brief — {lead.display_name} ({lead.lead_id})
*Received: {_format_date(lead.received_at)} | Channel: {lead.channel_display} | Type: Negotiation Consultation*

## Buyer Snapshot
{lead.display_name} is **not searching for a new property** — they are asking for strategy advice on an active offer situation. This is a **consultation request**, handled differently from standard buyer intake.

## What They're Asking
{msg_summary}

## Property in Question
**Address:** {address}{mls_note}

## Realtor Alerts
- This is a negotiation inquiry — do not run a property search or send listings
- Buyer has already identified a target — determine if they have agent representation before investing time
- Seller motivation intel requires local market knowledge and network, not a database search
{alerts_str}

## Suggested Next Action
Call {lead.display_name} to understand the full deal context: what stage are negotiations at, do they have representation, what's driving the timeline, and what comparable sales support their offer price."""


def generate_vague_brief(
    lead: BuyerLead, intent: BuyerIntent, sample_listings: list[RankedListing]
) -> str:
    msg_summary = lead.message[:300] + ("..." if len(lead.message) > 300 else "")
    missing = intent.missing_info or ["budget", "preferred neighborhoods", "property type", "bedrooms", "timeline"]
    missing_list = "\n".join(f"- {m.replace('_', ' ').title()}" for m in missing)

    if sample_listings:
        props = []
        for i, r in enumerate(sample_listings[:3], 1):
            l = r.listing
            props.append(
                f"{i}. {l.address} | {l.neighborhood} | "
                f"${l.price:,} | {l.bedrooms or '?'}BR | {l.property_type}"
            )
        sample_str = "\n".join(props)
    else:
        sample_str = "Cannot generate sample properties without more constraints."

    contact_alert = (
        "No contact info — cannot reach out proactively"
        if not lead.has_contact
        else f"Contact available: {lead.buyer_email or lead.buyer_phone}"
    )

    return f"""# Lead Brief — {lead.display_name} ({lead.lead_id})
*Received: {_format_date(lead.received_at)} | Channel: {lead.channel_display} | Priority: MEDIUM (Discovery Call Needed)*

## Buyer Snapshot
{lead.display_name} has expressed interest in buying in Miami but provided minimal details. The first call is a **discovery conversation**, not a showing.

## What They Said
"{msg_summary}"

## Information Needed Before Searching
The following critical information is absent — the realtor must gather these before any search:
{missing_list}

## Sample Properties (Broad Match — Illustrative Only)
{sample_str}

## Realtor Alerts
- Near-zero constraints make accurate property matching impossible
- First call goal: establish budget, neighborhood, timeline, and property type in that order
- {contact_alert}

## Suggested Next Action
Call {lead.display_name} with a structured discovery script: budget range first, then area, then property type. This call determines whether this lead is worth pursuing further."""


SYNTHESIS_SYSTEM_PROMPT = """You are a senior Miami real estate agent writing a Lead Brief for a colleague who will call this buyer.

Your colleague is busy — make the brief scannable and actionable. They'll read it in under 2 minutes on their phone.

WRITE IN THIS EXACT MARKDOWN STRUCTURE:

# Lead Brief — {BUYER_NAME} ({LEAD_ID})
*Received: {DATE} | Channel: {CHANNEL} | Priority: {PRIORITY}*

## Buyer Snapshot
[2-3 sentences: who they are, what they want, urgency. Mention if relocating, investor, first-timer, cash buyer.]

## What They're Looking For
[Bullet list of stated requirements AND inferred needs. Include budget, beds/baths, neighborhoods, must-haves, timeline.]

## Matched Properties
[For each property:]
**[N]. [Address] | [Neighborhood] | [Price] | [Beds]BR/[Baths]BA | [Type]**
*Why this fits:* [1-2 specific sentences. Cite actual features. Not generic praise.]
[Flag "Active Under Contract" if applicable]
[Flag "0 bedrooms listed — verify with listing agent" if bedrooms=0]

## Realtor Alerts
[Direct, specific flags — no filler. Include:]
- Inventory scarcity if ≤2 matches found
- Missing info the realtor must ask
- Cash buyer or multi-property investor = priority
- Hard requirements not found in results
- Accessibility/walkability needs that require manual verification
- Urgency deadlines
- No contact info

## Tone Guidance
[Include ONLY if tone_flag is not standard. 1-2 sentences on how to approach this specific buyer.]

## Suggested Next Action
[ONE concrete, specific sentence. What to do FIRST and exactly WHY.]

RULES:
- Be specific. "Only 1 townhouse matches in Brickell under $750K" beats "limited inventory".
- Name actual features from the data when explaining fit.
- Never mention owner names or phone numbers.
- If buyer needs walkability/transit access for elderly or car-free lifestyle, flag it explicitly — MLS has no walkability data."""


def _build_synthesis_prompt(
    lead: BuyerLead,
    intent: BuyerIntent,
    ranked_listings: list[RankedListing],
    search_diagnostics: dict,
    processing_notes: list[str],
) -> str:
    priority = compute_priority(lead, intent, search_diagnostics)

    listings_section = ""
    if ranked_listings:
        listings_section = "MATCHED PROPERTIES:\n"
        for i, ranked in enumerate(ranked_listings, 1):
            l = ranked.listing
            listings_section += f"\n{i}. {l.to_display()}\n"
            if ranked.match_reasons:
                listings_section += f"   Match signals: {'; '.join(ranked.match_reasons)}\n"
    else:
        listings_section = "MATCHED PROPERTIES: None found matching constraints.\n"

    context_notes = []
    if search_diagnostics.get("relaxed_search"):
        context_notes.append(
            "Search was relaxed (neighborhood/type filters removed) to find these results — "
            "some may not be in buyer's preferred area."
        )
    if search_diagnostics.get("scarce_inventory"):
        count = search_diagnostics.get("scarce_count", 0)
        context_notes.append(
            f"SCARCE INVENTORY: Only {count} listing(s) match all hard constraints. "
            "Mention this explicitly in Realtor Alerts."
        )
    if search_diagnostics.get("hard_keyword_gaps"):
        gaps = search_diagnostics["hard_keyword_gaps"]
        context_notes.append(
            f"Hard requirement(s) not found in matched listings: {', '.join(gaps)}. "
            "Flag this prominently."
        )

    context_str = (
        "\nSEARCH CONTEXT:\n" + "\n".join(f"- {n}" for n in context_notes)
        if context_notes else ""
    )

    notes_str = ""
    if processing_notes:
        notes_str = "\nSYSTEM NOTES:\n" + "\n".join(f"- {n}" for n in processing_notes)

    tone_note = TONE_GUIDANCE.get(intent.tone_flag, "")
    tone_str = f"\nTONE GUIDANCE: {tone_note}" if tone_note else ""

    return f"""Write a Lead Brief for this buyer.

BUYER INFO:
Name: {lead.display_name}
Lead ID: {lead.lead_id}
Date: {_format_date(lead.received_at)}
Channel: {lead.channel_display}
Priority: {priority}
Contact: {('Email: ' + lead.buyer_email) if lead.buyer_email else ''} {('Phone: ' + lead.buyer_phone) if lead.buyer_phone else ''} {'(NO CONTACT INFO)' if not lead.has_contact else ''}

ORIGINAL INQUIRY:
{lead.message}

PARSED INTENT:
- Budget: {f'${intent.max_price:,}' if intent.max_price else 'Not stated'}{f' (floor: ${intent.min_price:,})' if intent.min_price else ''}
- Bedrooms: {f'{intent.min_bedrooms}+' if intent.min_bedrooms else 'Not specified'}
- Bathrooms: {f'{intent.min_bathrooms}+' if intent.min_bathrooms else 'Not specified'}
- Property types: {', '.join(intent.property_types) if intent.property_types else 'Not specified'}
- Neighborhoods: {', '.join(intent.neighborhoods) if intent.neighborhoods else 'Not specified'}
- Keywords: {', '.join(intent.keywords) if intent.keywords else 'None'}
- Buyer type: {intent.buyer_type.value}
- Urgency: {intent.urgency.value}
- Cash buyer: {'YES — prioritize' if intent.is_cash_buyer else 'No'}
- Properties sought: {intent.num_properties_sought if intent.num_properties_sought else 'Single'}
- Missing info: {', '.join(intent.missing_info) if intent.missing_info else 'None'}
{tone_str}

{listings_section}{context_str}{notes_str}

Write the Lead Brief now. Be specific and actionable."""


def _llm_synthesize(
    lead: BuyerLead,
    intent: BuyerIntent,
    ranked_listings: list[RankedListing],
    search_diagnostics: dict,
    processing_notes: list[str],
) -> str:
    user_prompt = _build_synthesis_prompt(
        lead, intent, ranked_listings, search_diagnostics, processing_notes
    )
    try:
        t0 = time.time()
        response = ollama.chat(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": SYNTHESIS_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            options={
                "temperature": 0.3,
                "num_predict": 1400,
            },
        )
        elapsed = time.time() - t0
        logger.info(f"[{lead.lead_id}] Synthesis complete in {elapsed:.1f}s")

        brief = response["message"]["content"].strip()
        if not brief.startswith("#"):
            idx = brief.find("# Lead Brief")
            if idx > 0:
                brief = brief[idx:]
        return brief

    except Exception as e:
        logger.error(f"[{lead.lead_id}] Synthesis LLM failed: {e}")
        return _fallback_brief(lead, intent, ranked_listings, search_diagnostics, processing_notes)


def _fallback_brief(
    lead: BuyerLead,
    intent: BuyerIntent,
    ranked_listings: list[RankedListing],
    search_diagnostics: dict,
    processing_notes: list[str],
) -> str:
    priority = compute_priority(lead, intent, search_diagnostics)
    lines = [
        f"# Lead Brief — {lead.display_name} ({lead.lead_id})",
        f"*Received: {_format_date(lead.received_at)} | Channel: {lead.channel_display} | Priority: {priority}*",
        "*Generated via fallback (LLM unavailable)*",
        "",
        "## Buyer Snapshot",
        f"{'Cash buyer. ' if intent.is_cash_buyer else ''}"
        f"Budget: {'$' + f'{intent.max_price:,}' if intent.max_price else 'not stated'}. "
        f"Urgency: {intent.urgency.value}.",
        "",
        "## What They're Looking For",
    ]
    if intent.max_price:
        lines.append(f"- Budget: up to ${intent.max_price:,}")
    if intent.min_bedrooms:
        lines.append(f"- Bedrooms: {intent.min_bedrooms}+")
    if intent.neighborhoods:
        lines.append(f"- Neighborhoods: {', '.join(intent.neighborhoods)}")
    if intent.is_cash_buyer:
        lines.append("- **Cash purchase**")
    if intent.num_properties_sought:
        lines.append(f"- Seeking {intent.num_properties_sought} properties")
    if intent.keywords:
        lines.append(f"- Must-haves: {', '.join(intent.keywords)}")
    if intent.missing_info:
        lines.append(f"- Missing: {', '.join(intent.missing_info)}")

    lines += ["", "## Matched Properties"]
    if ranked_listings:
        for i, r in enumerate(ranked_listings, 1):
            l = r.listing
            lines.append(
                f"**{i}. {l.address} | {l.neighborhood} | "
                f"${l.price:,} | {l.bedrooms or '?'}BR | {l.property_type}**"
            )
            if r.match_reasons:
                lines.append(f"*Why:* {'; '.join(r.match_reasons)}")
            lines.append("")
    else:
        lines.append("No matching properties found.")

    lines += ["", "## Realtor Alerts"]
    if search_diagnostics.get("scarce_inventory"):
        lines.append(f"- Scarce inventory: only {search_diagnostics['scarce_count']} match(es)")
    if search_diagnostics.get("hard_keyword_gaps"):
        lines.append(f"- Hard requirements not in results: {', '.join(search_diagnostics['hard_keyword_gaps'])}")
    for note in processing_notes:
        lines.append(f"- {note}")
    if not lead.has_contact:
        lines.append("- No contact information")

    lines += [
        "",
        "## Suggested Next Action",
        f"Contact {lead.display_name} to discuss requirements and schedule showings.",
    ]
    return "\n".join(lines)


def synthesize_brief(
    lead: BuyerLead,
    intent: BuyerIntent,
    ranked_listings: list[RankedListing],
    search_diagnostics: dict,
    processing_notes: list[str],
) -> str:
    if search_diagnostics.get("impossible_budget") or (
        intent.is_unrealistic and not ranked_listings
    ):
        return generate_impossible_brief(lead, intent, search_diagnostics)

    if intent.lead_type == LeadType.NEGOTIATION_CONSULTATION:
        return generate_negotiation_brief(lead, intent)

    if intent.lead_type == LeadType.VAGUE_INQUIRY or (
        not ranked_listings and len(intent.missing_info) >= 3
    ):
        return generate_vague_brief(lead, intent, ranked_listings)

    return _llm_synthesize(lead, intent, ranked_listings, search_diagnostics, processing_notes)