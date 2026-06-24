"""
Core data models for AgentMira Buyer Lead Intake Agent.
All inter-stage contracts are defined here.

Updated after real data analysis:
  - BuyerLead fields match actual JSON keys (buyer_name, buyer_email, buyer_phone)
  - BuyerIntent has is_cash_buyer, num_properties_sought, tone_flag fields
  - LEAD-003 "Anonymous (form not filled)" handled in display_name
  - 0-bedroom listings treated as data quality issue, not studio
"""

from __future__ import annotations
from pydantic import BaseModel, Field, field_validator
from typing import Optional
from enum import Enum


class ListingStatus(str, Enum):
    ACTIVE = "Active"
    PENDING = "Pending"
    ACTIVE_UNDER_CONTRACT = "Active Under Contract"


class PropertyType(str, Enum):
    CONDO = "Condo"
    SINGLE_FAMILY = "Single Family"
    MULTI_FAMILY = "Multi-Family"
    VILLA = "Villa"
    TOWNHOUSE = "Townhouse"


class BuyerType(str, Enum):
    PRIMARY_RESIDENCE = "primary_residence"
    INVESTOR = "investor"
    VACATION = "vacation"
    RELOCATION = "relocation"


class Urgency(str, Enum):
    URGENT = "urgent"
    NORMAL = "normal"
    EXPLORATORY = "exploratory"


class LeadType(str, Enum):
    BUYER_SEARCH = "buyer_search"
    NEGOTIATION_CONSULTATION = "negotiation"
    IMPOSSIBLE_BUDGET = "impossible_budget"
    VAGUE_INQUIRY = "vague_inquiry"


class ToneFlag(str, Enum):
    STANDARD = "standard"
    REASSURE = "reassure"      
    INVESTOR = "investor"       
    LUXURY = "luxury"           
    FAMILY = "family"           


class BuyerIntent(BaseModel):
    max_price: Optional[int] = Field(None)
    min_price: Optional[int] = Field(None)
    min_bedrooms: Optional[int] = None
    max_bedrooms: Optional[int] = None
    min_bathrooms: Optional[float] = None
    property_types: Optional[list[str]] = None
    neighborhoods: Optional[list[str]] = None
    listing_status_filter: list[str] = Field(
        default=["Active", "Active Under Contract"]
    )

    keywords: list[str] = Field(default_factory=list)

    semantic_query: str = Field(default="")

    buyer_type: BuyerType = BuyerType.PRIMARY_RESIDENCE
    urgency: Urgency = Urgency.NORMAL
    lead_type: LeadType = LeadType.BUYER_SEARCH
    tone_flag: ToneFlag = ToneFlag.STANDARD

    is_cash_buyer: bool = False

    num_properties_sought: Optional[int] = None

    missing_info: list[str] = Field(default_factory=list)
    is_unrealistic: bool = False
    unrealistic_reason: str = ""
    specific_address_mentioned: Optional[str] = Field(None)
    injection_detected: bool = Field(False)

    @field_validator("max_price", "min_price", mode="before")
    @classmethod
    def parse_price(cls, v):
        if v is None:
            return None
        if isinstance(v, str):
            v = v.replace(",", "").replace("$", "").strip()
            
            if v.upper().endswith("M"):
                try:
                    return int(float(v[:-1]) * 1_000_000)
                except ValueError:
                    return None
            if v.upper().endswith("K"):
                try:
                    return int(float(v[:-1]) * 1_000)
                except ValueError:
                    return None
            try:
                return int(float(v))
            except ValueError:
                return None
        return int(v) if v else None

    @field_validator("neighborhoods", mode="before")
    @classmethod
    def normalize_neighborhoods(cls, v):
        if not v:
            return None
        
        canonical = {
            "Aventura", "Bal Harbour", "Brickell", "Coconut Grove",
            "Coral Gables", "Doral", "Downtown Miami", "Edgewater",
            "Key Biscayne", "Miami Beach", "Mid-Beach", "North Beach",
            "North Miami", "Pinecrest", "South Beach", "Wynwood"
        }
        alias_map = {
            "south of fifth": "South Beach",
            "sobe": "South Beach",
            "soflo": "South Beach",
            "mid beach": "Mid-Beach",
            "midbeach": "Mid-Beach",
            "downtown": "Downtown Miami",
            "downtown miami": "Downtown Miami",
            "key biscayne": "Key Biscayne",
            "bal harbor": "Bal Harbour",
            "bal harbour": "Bal Harbour",
            "coconut grove": "Coconut Grove",
            "coral gables": "Coral Gables",
            "north miami": "North Miami",
            "north beach": "North Beach",
            "miami beach": "Miami Beach",
        }
        result = []
        for n in v:
            n_clean = n.strip()
            lower = n_clean.lower()
            if lower in alias_map:
                mapped = alias_map[lower]
                if mapped not in result:
                    result.append(mapped)
            elif n_clean in canonical:
                if n_clean not in result:
                    result.append(n_clean)
            else:
                for c in canonical:
                    if lower in c.lower() or c.lower() in lower:
                        if c not in result:
                            result.append(c)
                        break
        return result if result else None


class MLSListing(BaseModel):
    listing_id: str
    address: str
    neighborhood: str
    city: str
    price: Optional[int] = None
    bedrooms: Optional[int] = None
    bathrooms: Optional[float] = None
    sqft: Optional[int] = None
    year_built: Optional[int] = None
    property_type: str
    listing_status: str
    days_on_market: Optional[int] = None
    features: list[str] = Field(default_factory=list)
    description: str = ""

    @property
    def has_zero_bedrooms(self) -> bool:
        """
        4 listings in the dataset have bedrooms=0.
        These are likely data entry errors, not studios.
        Flag them rather than filtering them out entirely.
        """
        return self.bedrooms == 0

    def to_display(self) -> str:
        beds = f"{self.bedrooms}BR" if self.bedrooms else ("?BR" if self.bedrooms is None else "Studio(?)")
        baths = f"{self.bathrooms}BA" if self.bathrooms else "?BA"
        sqft = f"{self.sqft:,} sqft" if self.sqft else ""
        price_str = f"${self.price:,}" if self.price else "Price N/A"
        dom = f"{self.days_on_market} DOM" if self.days_on_market is not None else ""
        status_flag = " ⚠️ Active Under Contract" if self.listing_status == "Active Under Contract" else ""
        features_str = ", ".join(self.features[:6]) if self.features else ""
        parts = [
            f"**{self.address}** | {self.neighborhood}",
            f"{price_str} | {beds}/{baths}",
        ]
        if sqft:
            parts.append(sqft)
        if dom:
            parts.append(dom)
        parts.append(f"Status: {self.listing_status}{status_flag}")
        if features_str:
            parts.append(f"Features: {features_str}")
        if self.description:
            parts.append(f"Desc: {self.description[:150]}")
        return " | ".join(parts)


class RankedListing(BaseModel):
    listing: MLSListing
    rrf_score: float
    dense_rank: Optional[int] = None
    sparse_rank: Optional[int] = None
    match_reasons: list[str] = Field(default_factory=list)


class BuyerLead(BaseModel):
    lead_id: str
    buyer_name: Optional[str] = None  
    buyer_email: Optional[str] = None      
    buyer_phone: Optional[str] = None    
    channel: Optional[str] = None
    received_at: Optional[str] = None
    message: str

    @property
    def display_name(self) -> str:
        name = self.buyer_name or ""
        
        if not name or name.lower().startswith("anonymous"):
            return "Anonymous"
        return name

    @property
    def has_contact(self) -> bool:
        email = (self.buyer_email or "").strip()
        phone = (self.buyer_phone or "").strip()
        return bool(email or phone)

    @property
    def channel_display(self) -> str:
        """Normalize channel values for display."""
        mapping = {
            "website_form": "Website Form",
            "referral": "Referral",
            "website": "Website",
            "phone": "Phone",
            "email": "Email",
            "walkin": "Walk-in",
        }
        return mapping.get((self.channel or "").lower(), self.channel or "Direct")


class LeadBrief(BaseModel):
    lead_id: str
    buyer_name: str
    intent: BuyerIntent
    ranked_listings: list[RankedListing]
    brief_markdown: str
    processing_notes: list[str] = Field(default_factory=list)
    