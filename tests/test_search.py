"""
Tests for hybrid search components:
  - Qdrant filter building
  - RRF fusion
  - Hard filter logic
  - Match reason generation
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
from src.models import BuyerIntent, MLSListing, LeadType
from src.search import build_qdrant_filter, reciprocal_rank_fusion


class TestBuildQdrantFilter:
    def test_empty_intent_has_status_filter(self):
        intent = BuyerIntent()
        f = build_qdrant_filter(intent)
        assert f is not None
        assert len(f.must) >= 1

    def test_price_filter_added(self):
        intent = BuyerIntent(max_price=700000)
        f = build_qdrant_filter(intent)
        keys = [c.key for c in f.must]
        assert "price" in keys

    def test_neighborhood_filter_added(self):
        intent = BuyerIntent(neighborhoods=["Brickell", "Downtown Miami"])
        f = build_qdrant_filter(intent)
        keys = [c.key for c in f.must]
        assert "neighborhood" in keys

    def test_no_neighborhood_filter_when_none(self):
        intent = BuyerIntent(neighborhoods=None)
        f = build_qdrant_filter(intent)
        keys = [c.key for c in f.must]
        assert "neighborhood" not in keys

    def test_property_type_filter(self):
        intent = BuyerIntent(property_types=["Condo", "Townhouse"])
        f = build_qdrant_filter(intent)
        keys = [c.key for c in f.must]
        assert "property_type" in keys

    def test_min_bedrooms_filter(self):
        intent = BuyerIntent(min_bedrooms=3)
        f = build_qdrant_filter(intent)
        keys = [c.key for c in f.must]
        assert "bedrooms" in keys

    def test_full_intent_builds_complete_filter(self):
        intent = BuyerIntent(
            max_price=1400000,
            min_bedrooms=4,
            neighborhoods=["Coral Gables", "Coconut Grove"],
            property_types=["Single Family"],
            keywords=["pool", "home office"],
        )
        f = build_qdrant_filter(intent)
        keys = [c.key for c in f.must]
        assert "price" in keys
        assert "bedrooms" in keys
        assert "neighborhood" in keys
        assert "property_type" in keys


class TestRRF:
    def test_item_in_both_lists_scores_higher(self):
        dense = [1, 2, 3, 4, 5]
        sparse = [3, 1, 6, 7, 8]
        results = reciprocal_rank_fusion(dense, sparse, top_n=5)
        ids = [r[0] for r in results]
        scores = {r[0]: r[1] for r in results}
        assert scores[1] > scores[2]
        assert scores[3] > scores[4]

    def test_empty_lists(self):
        results = reciprocal_rank_fusion([], [])
        assert results == []

    def test_only_dense(self):
        results = reciprocal_rank_fusion([1, 2, 3], [])
        assert len(results) == 3
        ids = [r[0] for r in results]
        assert 1 in ids

    def test_top_n_respected(self):
        dense = list(range(20))
        sparse = list(range(10, 30))
        results = reciprocal_rank_fusion(dense, sparse, top_n=5)
        assert len(results) == 5

    def test_alpha_weighting(self):
        """Higher alpha should weight dense results more."""
        dense = [1, 2, 3]
        sparse = [10, 11, 12]
        results_high_alpha = reciprocal_rank_fusion(dense, sparse, alpha=0.9, top_n=3)
        results_low_alpha = reciprocal_rank_fusion(dense, sparse, alpha=0.1, top_n=3)
        high_alpha_ids = [r[0] for r in results_high_alpha]
        low_alpha_ids = [r[0] for r in results_low_alpha]
        dense_in_high = sum(1 for i in high_alpha_ids if i in dense)
        dense_in_low = sum(1 for i in low_alpha_ids if i in dense)
        assert dense_in_high >= dense_in_low

class TestMLSListing:
    def make_listing(self, **kwargs) -> MLSListing:
        defaults = {
            "listing_id": "TEST-001",
            "address": "123 Test St #100",
            "neighborhood": "Brickell",
            "city": "Miami",
            "price": 650000,
            "bedrooms": 2,
            "bathrooms": 2.0,
            "sqft": 1100,
            "year_built": 2018,
            "property_type": "Condo",
            "listing_status": "Active",
            "days_on_market": 45,
            "features": ["pool", "gym", "balcony"],
            "description": "Modern condo with city views",
        }
        defaults.update(kwargs)
        return MLSListing(**defaults)

    def test_to_display_includes_price(self):
        listing = self.make_listing()
        display = listing.to_display()
        assert "$650,000" in display

    def test_to_display_handles_null_bedrooms(self):
        listing = self.make_listing(bedrooms=None)
        display = listing.to_display()
        assert "?BR" in display

    def test_to_display_includes_neighborhood(self):
        listing = self.make_listing()
        display = listing.to_display()
        assert "Brickell" in display

    def test_listing_with_null_sqft(self):
        listing = self.make_listing(sqft=None)
        assert listing.sqft is None
        display = listing.to_display()
        assert display


if __name__ == "__main__":
    pytest.main([__file__, "-v"])