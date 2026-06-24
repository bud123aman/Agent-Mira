"""
Hybrid Search Engine — Stage 3

Improvements from real data analysis:
  - 0-bedroom listings (4 exist) flagged as data quality issue, not filtered as valid studios
  - LEAD-002: Only 1 Coral Gables/Pinecrest 4BR+ pool match → scarcity flag
  - LEAD-009: Only 1 Brickell townhouse ≤$750K (Active Under Contract) → critical flag
  - LEAD-011: 0 pet-friendly condos ≤$400K near Wynwood → honest no-result handling
  - LEAD-010: boat dock treated as hard keyword, not soft preference
  - Inventory scarcity detection (≤2 results) added to diagnostics
"""

from __future__ import annotations
import logging
from typing import Optional

from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Filter,
    FieldCondition,
    Range,
    MatchAny,
)
from rank_bm25 import BM25Okapi

from src.models import BuyerIntent, MLSListing, RankedListing

logger = logging.getLogger(__name__)

TOP_K_DENSE = 20
TOP_K_SPARSE = 20
TOP_K_FINAL = 5
RRF_K = 60
RRF_ALPHA = 0.65

HARD_REQUIREMENT_KEYWORDS = {"boat dock", "pool", "garage", "elevator", "single story"}


def build_qdrant_filter(intent: BuyerIntent) -> Optional[Filter]:
    conditions = []

    conditions.append(
        FieldCondition(
            key="listing_status",
            match=MatchAny(any=intent.listing_status_filter),
        )
    )

    if intent.max_price is not None:
        conditions.append(
            FieldCondition(key="price", range=Range(lte=intent.max_price))
        )
    if intent.min_price is not None:
        conditions.append(
            FieldCondition(key="price", range=Range(gte=intent.min_price))
        )
    if intent.min_bedrooms is not None:
        conditions.append(
            FieldCondition(key="bedrooms", range=Range(gte=intent.min_bedrooms))
        )
    if intent.max_bedrooms is not None:
        conditions.append(
            FieldCondition(key="bedrooms", range=Range(lte=intent.max_bedrooms))
        )
    if intent.min_bathrooms is not None:
        conditions.append(
            FieldCondition(key="bathrooms", range=Range(gte=intent.min_bathrooms))
        )
    if intent.neighborhoods:
        conditions.append(
            FieldCondition(
                key="neighborhood",
                match=MatchAny(any=intent.neighborhoods),
            )
        )
    if intent.property_types:
        conditions.append(
            FieldCondition(
                key="property_type",
                match=MatchAny(any=intent.property_types),
            )
        )

    return Filter(must=conditions) if conditions else None


def reciprocal_rank_fusion(
    dense_ids: list[int],
    sparse_ids: list[int],
    alpha: float = RRF_ALPHA,
    k: int = RRF_K,
    top_n: int = TOP_K_FINAL,
) -> list[tuple[int, float]]:
    scores: dict[int, float] = {}
    for rank, lid in enumerate(dense_ids):
        scores[lid] = scores.get(lid, 0.0) + alpha * (1.0 / (k + rank + 1))
    for rank, lid in enumerate(sparse_ids):
        scores[lid] = scores.get(lid, 0.0) + (1.0 - alpha) * (1.0 / (k + rank + 1))
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return ranked[:top_n]


class HybridSearchEngine:
    def __init__(
        self,
        qdrant_client: QdrantClient,
        bm25_index: BM25Okapi,
        listings: list[MLSListing],
        embed_model_name: str = "BAAI/bge-small-en-v1.5",
    ):
        self.client = qdrant_client
        self.bm25 = bm25_index
        self.listings = listings
        logger.info(f"Loading embedding model: {embed_model_name}")
        self.embed_model = SentenceTransformer(embed_model_name)
        self._market_floor: Optional[int] = None
        self._market_ceiling: Optional[int] = None

    @property
    def market_floor(self) -> int:
        if self._market_floor is None:
            prices = [
                l.price for l in self.listings
                if l.price and l.listing_status in ("Active", "Active Under Contract")
            ]
            self._market_floor = min(prices) if prices else 0
        return self._market_floor

    @property
    def market_ceiling(self) -> int:
        if self._market_ceiling is None:
            prices = [
                l.price for l in self.listings
                if l.price and l.listing_status in ("Active", "Active Under Contract")
            ]
            self._market_ceiling = max(prices) if prices else 0
        return self._market_ceiling

    def search(
        self,
        intent: BuyerIntent,
        lead_id: str = "unknown",
    ) -> tuple[list[RankedListing], dict]:
        diagnostics = {}

        if intent.max_price is not None and intent.max_price < self.market_floor:
            logger.info(
                f"[{lead_id}] Budget ${intent.max_price:,} below market floor "
                f"${self.market_floor:,}."
            )
            diagnostics["impossible_budget"] = True
            diagnostics["market_floor"] = self.market_floor
            diagnostics["budget_gap"] = self.market_floor - intent.max_price
            return [], diagnostics

        query_text = self._build_query_text(intent)
        query_vector = self.embed_model.encode(
            query_text, normalize_embeddings=True
        ).tolist()

        qdrant_filter = build_qdrant_filter(intent)

        try:
            dense_results = self.client.search(
                collection_name="mls_listings",
                query_vector=query_vector,
                query_filter=qdrant_filter,
                limit=TOP_K_DENSE,
                with_payload=True,
            )
        except Exception as e:
            logger.error(f"[{lead_id}] Qdrant search failed: {e}")
            dense_results = []

        dense_ids = [hit.id for hit in dense_results]
        diagnostics["dense_count"] = len(dense_results)

        if len(dense_results) == 0:
            logger.info(f"[{lead_id}] Zero dense results — relaxing neighborhood/type filters")
            relaxed_intent = intent.model_copy()
            relaxed_intent.neighborhoods = None
            relaxed_intent.property_types = None
            relaxed_filter = build_qdrant_filter(relaxed_intent)
            try:
                dense_results = self.client.search(
                    collection_name="mls_listings",
                    query_vector=query_vector,
                    query_filter=relaxed_filter,
                    limit=TOP_K_DENSE,
                    with_payload=True,
                )
                dense_ids = [hit.id for hit in dense_results]
                diagnostics["relaxed_search"] = True
                diagnostics["relaxed_count"] = len(dense_results)
            except Exception as e:
                logger.error(f"[{lead_id}] Relaxed search failed: {e}")

        bm25_tokens = self._build_bm25_query(intent)
        bm25_scores = self.bm25.get_scores(bm25_tokens)
        filtered_indices = self._apply_hard_filters(intent)
        scored = [
            (idx, bm25_scores[idx])
            for idx in filtered_indices
            if bm25_scores[idx] > 0
        ]
        scored.sort(key=lambda x: x[1], reverse=True)
        sparse_ids = [idx for idx, _ in scored[:TOP_K_SPARSE]]
        diagnostics["sparse_count"] = len(sparse_ids)

        if not dense_ids and not sparse_ids:
            diagnostics["zero_results"] = True
            return [], diagnostics

        fused = reciprocal_rank_fusion(
            dense_ids=dense_ids,
            sparse_ids=sparse_ids,
            top_n=TOP_K_FINAL,
        )

        dense_rank_map = {lid: rank for rank, lid in enumerate(dense_ids)}
        sparse_rank_map = {lid: rank for rank, lid in enumerate(sparse_ids)}

        ranked = []
        for listing_idx, rrf_score in fused:
            if listing_idx >= len(self.listings):
                continue
            listing = self.listings[listing_idx]

            if listing.has_zero_bedrooms:
                logger.debug(f"[{lead_id}] Listing {listing.listing_id} has 0 bedrooms — data quality flag")

            match_reasons = self._explain_match(listing, intent)
            ranked.append(
                RankedListing(
                    listing=listing,
                    rrf_score=rrf_score,
                    dense_rank=dense_rank_map.get(listing_idx),
                    sparse_rank=sparse_rank_map.get(listing_idx),
                    match_reasons=match_reasons,
                )
            )

        final_count = len(ranked)
        diagnostics["final_count"] = final_count
        if 0 < final_count <= 2:
            diagnostics["scarce_inventory"] = True
            diagnostics["scarce_count"] = final_count

        hard_kws = [kw for kw in intent.keywords if kw.lower() in HARD_REQUIREMENT_KEYWORDS]
        if hard_kws and ranked:
            for kw in hard_kws:
                matched = sum(
                    1 for r in ranked
                    if any(kw.lower() in f.lower() for f in r.listing.features)
                )
                if matched < len(ranked) // 2:
                    diagnostics.setdefault("hard_keyword_gaps", []).append(kw)

        logger.info(
            f"[{lead_id}] Search: dense={diagnostics['dense_count']} "
            f"sparse={diagnostics['sparse_count']} final={final_count}"
            + (" SCARCE" if diagnostics.get("scarce_inventory") else "")
        )

        return ranked, diagnostics

    def _build_query_text(self, intent: BuyerIntent) -> str:
        parts = []
        if intent.semantic_query:
            parts.append(intent.semantic_query)
        if intent.neighborhoods:
            parts.append(" ".join(intent.neighborhoods))
        if intent.property_types:
            parts.append(" ".join(intent.property_types))
        if intent.keywords:
            parts.append(" ".join(intent.keywords))
        return " ".join(parts) if parts else "residential property Miami"

    def _build_bm25_query(self, intent: BuyerIntent) -> list[str]:
        tokens = []
        for kw in intent.keywords:
            tokens.extend(kw.lower().split())
        if intent.neighborhoods:
            for n in intent.neighborhoods:
                tokens.extend(n.lower().split())
        if intent.property_types:
            for pt in intent.property_types:
                tokens.extend(pt.lower().split())
        return tokens if tokens else ["property", "miami"]

    def _apply_hard_filters(self, intent: BuyerIntent) -> list[int]:
        result = []
        for idx, listing in enumerate(self.listings):
            if listing.listing_status not in intent.listing_status_filter:
                continue
            if intent.max_price and listing.price and listing.price > intent.max_price:
                continue
            if intent.min_price and listing.price and listing.price < intent.min_price:
                continue
            if intent.min_bedrooms and listing.bedrooms is not None:
                if listing.bedrooms < intent.min_bedrooms:
                    continue
            if intent.neighborhoods and listing.neighborhood not in intent.neighborhoods:
                continue
            if intent.property_types and listing.property_type not in intent.property_types:
                continue
            result.append(idx)
        return result

    def _explain_match(
        self, listing: MLSListing, intent: BuyerIntent
    ) -> list[str]:
        reasons = []

        if intent.max_price and listing.price:
            pct_under = ((intent.max_price - listing.price) / intent.max_price) * 100
            if pct_under > 15:
                reasons.append(
                    f"${listing.price:,} is {pct_under:.0f}% under budget — strong negotiating room"
                )
            elif pct_under >= 0:
                reasons.append(f"${listing.price:,} fits within budget")
            else:
                reasons.append(f"${listing.price:,} — ${abs(listing.price - intent.max_price):,} over budget")

        if intent.min_bedrooms and listing.bedrooms is not None:
            if listing.bedrooms > intent.min_bedrooms:
                reasons.append(f"{listing.bedrooms}BR exceeds {intent.min_bedrooms}BR minimum")
            elif listing.bedrooms == intent.min_bedrooms:
                reasons.append(f"Exact {listing.bedrooms}BR match")

        if listing.has_zero_bedrooms:
            reasons.append("Bedrooms listed as 0 — likely data entry error, verify with listing agent")

        if intent.keywords:
            matched = [
                kw for kw in intent.keywords
                if any(kw.lower() in f.lower() for f in listing.features)
                or kw.lower() in listing.description.lower()
            ]
            missing = [
                kw for kw in intent.keywords
                if kw.lower() in HARD_REQUIREMENT_KEYWORDS
                and kw not in matched
            ]
            if matched:
                reasons.append(f"Has: {', '.join(matched)}")
            if missing:
                reasons.append(f"Missing hard requirement: {', '.join(missing)}")

        if listing.days_on_market is not None:
            if listing.days_on_market > 90:
                reasons.append(f"{listing.days_on_market} DOM — highly motivated seller")
            elif listing.days_on_market > 60:
                reasons.append(f"{listing.days_on_market} DOM — seller likely flexible")
            elif listing.days_on_market < 7:
                reasons.append(f"Fresh listing ({listing.days_on_market} DOM) — act fast")

        if listing.listing_status == "Active Under Contract":
            reasons.append("Active Under Contract — backup offer only")

        return reasons