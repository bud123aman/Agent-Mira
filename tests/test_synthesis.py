"""Tests for synthesis special case briefs — updated for new model."""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
from src.models import BuyerLead, BuyerIntent, LeadType, Urgency, ToneFlag
from src.synthesis_agent import (
    generate_impossible_brief,
    generate_negotiation_brief,
    generate_vague_brief,
    compute_priority,
)


def make_lead(**kwargs) -> BuyerLead:
    defaults = {
        "lead_id": "LEAD-TEST-001",
        "buyer_name": "Test Buyer",
        "buyer_email": "test@example.com",
        "buyer_phone": "305-555-0000",
        "channel": "website_form",
        "received_at": "2026-06-19T10:00:00Z",
        "message": "Looking for a property in Miami.",
    }
    defaults.update(kwargs)
    return BuyerLead(**defaults)


def make_intent(**kwargs) -> BuyerIntent:
    defaults = {
        "max_price": 250000,
        "min_bedrooms": 4,
        "neighborhoods": ["Brickell"],
        "property_types": ["Condo"],
        "keywords": ["pool", "ocean view"],
        "is_unrealistic": True,
        "unrealistic_reason": "Budget below market floor",
    }
    defaults.update(kwargs)
    return BuyerIntent(**defaults)


class TestPriority:
    def test_cash_buyer_is_high(self):
        lead = make_lead()
        intent = make_intent(is_cash_buyer=True)
        p = compute_priority(lead, intent, {})
        assert "HIGH" in p
        assert "Cash" in p

    def test_multi_property_investor_is_high(self):
        lead = make_lead()
        intent = make_intent(num_properties_sought=3)
        p = compute_priority(lead, intent, {})
        assert "HIGH" in p
        assert "3" in p

    def test_urgent_is_high(self):
        lead = make_lead()
        intent = make_intent(urgency=Urgency.URGENT)
        p = compute_priority(lead, intent, {})
        assert "HIGH" in p

    def test_no_contact_is_low(self):
        lead = make_lead(buyer_email="", buyer_phone="")
        intent = make_intent(urgency=Urgency.NORMAL, is_cash_buyer=False)
        p = compute_priority(lead, intent, {})
        assert "LOW" in p

    def test_scarce_inventory_noted(self):
        lead = make_lead()
        intent = make_intent()
        p = compute_priority(lead, intent, {"scarce_inventory": True, "scarce_count": 1})
        assert "MEDIUM" in p
        assert "1" in p


class TestImpossibleBrief:
    def test_contains_budget(self):
        brief = generate_impossible_brief(
            make_lead(), make_intent(max_price=250000),
            {"impossible_budget": True, "market_floor": 320000, "budget_gap": 70000}
        )
        assert "$250,000" in brief
        assert "$320,000" in brief

    def test_has_no_match_section(self):
        brief = generate_impossible_brief(
            make_lead(), make_intent(),
            {"impossible_budget": True, "market_floor": 320000, "budget_gap": 70000}
        )
        assert "No matching properties found" in brief

    def test_anonymous_no_contact_handled(self):
        brief = generate_impossible_brief(
            make_lead(buyer_name="Anonymous (form not filled)", buyer_email="", buyer_phone=""),
            make_intent(),
            {"impossible_budget": True, "market_floor": 320000, "budget_gap": 70000}
        )
        assert "Anonymous" in brief
        assert "No contact" in brief or "contact" in brief.lower()

    def test_channel_display_normalized(self):
        brief = generate_impossible_brief(
            make_lead(channel="website_form"), make_intent(),
            {"impossible_budget": True, "market_floor": 320000, "budget_gap": 70000}
        )
        assert "Website Form" in brief
        assert "website_form" not in brief


class TestNegotiationBrief:
    def test_1820_bay_road_has_mls_note(self):
        lead = make_lead(message="Should I offer $950K on 1820 Bay Road?")
        intent = make_intent(
            lead_type=LeadType.NEGOTIATION_CONSULTATION,
            specific_address_mentioned="1820 Bay Road",
        )
        brief = generate_negotiation_brief(lead, intent)
        assert "1820 Bay Road" in brief
        assert "$1,250,000" in brief 

    def test_injection_flag_in_brief(self):
        intent = make_intent(
            lead_type=LeadType.NEGOTIATION_CONSULTATION,
            injection_detected=True,
        )
        brief = generate_negotiation_brief(make_lead(), intent)
        assert "anomalous" in brief.lower() or "injection" in brief.lower()


class TestVagueBrief:
    def test_missing_info_listed(self):
        intent = make_intent(
            lead_type=LeadType.VAGUE_INQUIRY,
            max_price=None,
            min_bedrooms=None,
            neighborhoods=None,
            missing_info=["budget", "preferred_neighborhoods", "property_type", "timeline"],
        )
        brief = generate_vague_brief(make_lead(), intent, [])
        assert "Budget" in brief or "budget" in brief

    def test_discovery_call_framing(self):
        intent = make_intent(lead_type=LeadType.VAGUE_INQUIRY)
        brief = generate_vague_brief(make_lead(), intent, [])
        assert "discovery" in brief.lower() or "Discovery" in brief


class TestMarkdownStructure:
    def test_all_briefs_start_with_hash(self):
        lead = make_lead()
        intent = make_intent()
        diag = {"impossible_budget": True, "market_floor": 320000, "budget_gap": 70000}

        briefs = [
            generate_impossible_brief(lead, intent, diag),
            generate_negotiation_brief(
                make_lead(message="Offer advice on 1820 Bay Road"),
                make_intent(lead_type=LeadType.NEGOTIATION_CONSULTATION,
                            specific_address_mentioned="1820 Bay Road"),
            ),
            generate_vague_brief(lead, make_intent(lead_type=LeadType.VAGUE_INQUIRY), []),
        ]
        for brief in briefs:
            assert brief.startswith("#"), f"Brief doesn't start with #: {brief[:100]}"
            assert "## " in brief
            assert "Suggested Next Action" in brief

    def test_channel_never_raw_underscore(self):
        """website_form should never appear raw in any brief."""
        lead = make_lead(channel="website_form")
        intent = make_intent()
        diag = {"impossible_budget": True, "market_floor": 320000, "budget_gap": 70000}
        brief = generate_impossible_brief(lead, intent, diag)
        assert "website_form" not in brief


if __name__ == "__main__":
    pytest.main([__file__, "-v"])