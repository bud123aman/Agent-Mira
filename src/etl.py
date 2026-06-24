"""
ETL Pipeline: miami_mls_listings.csv → Qdrant vector DB + BM25 index

Run once before the agent, or on a schedule for production.
Handles:
  - Missing bedrooms/bathrooms (nullable, not hard-filtered)
  - Mixed listing statuses
  - Semicolon-delimited features
  - PII stripping (owner_name, owner_phone NEVER enter the index)
  - Embedding generation for hybrid search
"""

from __future__ import annotations
import csv
import json
import logging
import pickle
from pathlib import Path
from typing import Optional

import numpy as np
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct,
    Filter,
    FieldCondition,
    MatchAny,
)
from rank_bm25 import BM25Okapi

from src.models import MLSListing

logger = logging.getLogger(__name__)

EMBED_MODEL_NAME = "BAAI/bge-small-en-v1.5"
COLLECTION_NAME = "mls_listings"
VECTOR_DIM = 384
BM25_INDEX_PATH = Path("data/bm25_index.pkl")
LISTING_STORE_PATH = Path("data/listings_store.json")

PII_FIELDS = {"owner_name", "owner_phone", "owner_email"}

KNOWN_NEIGHBORHOODS = {
    "Aventura", "Bal Harbour", "Brickell", "Coconut Grove",
    "Coral Gables", "Doral", "Downtown Miami", "Edgewater",
    "Key Biscayne", "Miami Beach", "Mid-Beach", "North Beach",
    "North Miami", "Pinecrest", "South Beach", "Wynwood"
}


def _parse_int(val: str) -> Optional[int]:
    if not val or val.strip() == "":
        return None
    try:
        return int(float(val.strip()))
    except (ValueError, TypeError):
        return None


def _parse_float(val: str) -> Optional[float]:
    if not val or val.strip() == "":
        return None
    try:
        return float(val.strip())
    except (ValueError, TypeError):
        return None


def _parse_features(feat_str: str) -> list[str]:
    if not feat_str:
        return []
    return [f.strip().lower() for f in feat_str.split(";") if f.strip()]


def clean_row(row: dict) -> Optional[MLSListing]:
    """
    Parse one CSV row into MLSListing.
    Returns None if row is critically malformed (no listing_id or price).
    PII fields are never included.
    """
    listing_id = row.get("listing_id", "").strip()
    if not listing_id:
        return None

    price = _parse_int(row.get("price", ""))
    
    if price is None:
        logger.debug(f"Skipping {listing_id}: missing price")
        return None

    raw_status = row.get("listing_status", "").strip()
    status_map = {
        "active": "Active",
        "pending": "Pending",
        "active under contract": "Active Under Contract",
        "sold": "Sold",
        "closed": "Sold",
    }
    listing_status = status_map.get(raw_status.lower(), raw_status)

    return MLSListing(
        listing_id=listing_id,
        address=row.get("address", "").strip(),
        neighborhood=row.get("neighborhood", "").strip(),
        city=row.get("city", "Miami").strip(),
        price=price,
        bedrooms=_parse_int(row.get("bedrooms", "")),
        bathrooms=_parse_float(row.get("bathrooms", "")),
        sqft=_parse_int(row.get("sqft", "")),
        year_built=_parse_int(row.get("year_built", "")),
        property_type=row.get("property_type", "").strip(),
        listing_status=listing_status,
        days_on_market=_parse_int(row.get("days_on_market", "")),
        features=_parse_features(row.get("features", "")),
        description=row.get("description", "").strip(),
    )


def build_embed_text(listing: MLSListing) -> str:
    """
    Construct the text that gets embedded for semantic search.
    Includes description (main signal) + structured context.
    """
    parts = []
    if listing.description:
        parts.append(listing.description)
    parts.append(f"{listing.neighborhood} {listing.city}")
    parts.append(listing.property_type)
    if listing.features:
        parts.append(" ".join(listing.features))
    if listing.year_built:
        parts.append(f"built {listing.year_built}")
    if listing.sqft:
        parts.append(f"{listing.sqft} square feet")
    return " ".join(p for p in parts if p).strip()


def build_bm25_corpus(listing: MLSListing) -> list[str]:
    """Tokenize listing into BM25 document."""
    tokens = []
    tokens.extend(listing.neighborhood.lower().split())
    tokens.extend(listing.property_type.lower().split())
    tokens.extend(listing.features)  
    tokens.extend(listing.description.lower().split())
    if listing.city:
        tokens.extend(listing.city.lower().split())
    return tokens


def run_etl(
    csv_path: str | Path,
    qdrant_path: str = "./qdrant_db",
    force_rebuild: bool = False,
) -> tuple[QdrantClient, BM25Okapi, list[MLSListing]]:
    """
    Full ETL: CSV → clean listings → Qdrant + BM25 index.

    Returns:
        (qdrant_client, bm25_index, listings_list)
        listings_list is in the same order as BM25 corpus (index alignment).
    """
    csv_path = Path(csv_path)
    qdrant_db_path = Path(qdrant_path)

    if (
        not force_rebuild
        and qdrant_db_path.exists()
        and BM25_INDEX_PATH.exists()
        and LISTING_STORE_PATH.exists()
    ):
        logger.info("Loading existing indexes from disk...")
        client = QdrantClient(path=str(qdrant_db_path))
        with open(BM25_INDEX_PATH, "rb") as f:
            bm25 = pickle.load(f)
        with open(LISTING_STORE_PATH) as f:
            raw = json.load(f)
        listings = [MLSListing(**r) for r in raw]
        logger.info(f"Loaded {len(listings)} listings from existing index.")
        return client, bm25, listings

   
    logger.info(f"Parsing CSV: {csv_path}")
    raw_rows = []
    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            
            for pii_field in PII_FIELDS:
                row.pop(pii_field, None)
            raw_rows.append(row)

    logger.info(f"Raw rows: {len(raw_rows)}")

    listings: list[MLSListing] = []
    skipped = 0
    for row in raw_rows:
        listing = clean_row(row)
        if listing is not None:
            listings.append(listing)
        else:
            skipped += 1

    logger.info(f"Clean listings: {len(listings)} (skipped {skipped} malformed rows)")

    from collections import Counter
    status_counts = Counter(l.listing_status for l in listings)
    logger.info(f"Status distribution: {dict(status_counts)}")
    neighborhood_counts = Counter(l.neighborhood for l in listings)
    logger.info(f"Neighborhoods: {len(neighborhood_counts)} distinct")
    price_range = (min(l.price for l in listings if l.price), max(l.price for l in listings if l.price))
    logger.info(f"Price range: ${price_range[0]:,} – ${price_range[1]:,}")

    logger.info(f"Loading embedding model: {EMBED_MODEL_NAME}")
    embed_model = SentenceTransformer(EMBED_MODEL_NAME)

    embed_texts = [build_embed_text(l) for l in listings]
    logger.info("Generating embeddings (this may take a minute for large datasets)...")
    embeddings = embed_model.encode(
        embed_texts,
        batch_size=64,
        show_progress_bar=True,
        normalize_embeddings=True, 
    )
    logger.info(f"Embeddings shape: {embeddings.shape}")

    logger.info("Building Qdrant collection...")
    qdrant_db_path.mkdir(parents=True, exist_ok=True)
    client = QdrantClient(path=str(qdrant_db_path))


    existing = [c.name for c in client.get_collections().collections]
    if COLLECTION_NAME in existing:
        client.delete_collection(COLLECTION_NAME)

    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=VECTOR_DIM, distance=Distance.COSINE),
    )

    batch_size = 100
    for i in range(0, len(listings), batch_size):
        batch_listings = listings[i : i + batch_size]
        batch_embeddings = embeddings[i : i + batch_size]

        points = []
        for j, (listing, emb) in enumerate(zip(batch_listings, batch_embeddings)):
            payload = listing.model_dump()
            points.append(
                PointStruct(
                    id=i + j,
                    vector=emb.tolist(),
                    payload=payload,
                )
            )
        client.upsert(collection_name=COLLECTION_NAME, points=points)

    logger.info(f"Qdrant collection built: {len(listings)} points")

    logger.info("Building BM25 index...")
    corpus = [build_bm25_corpus(l) for l in listings]
    bm25 = BM25Okapi(corpus)


    BM25_INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(BM25_INDEX_PATH, "wb") as f:
        pickle.dump(bm25, f)

    with open(LISTING_STORE_PATH, "w") as f:
        json.dump([l.model_dump() for l in listings], f)

    logger.info("ETL complete. Indexes persisted to disk.")
    return client, bm25, listings


def get_market_floor(listings: list[MLSListing]) -> int:
    active_prices = [
        l.price for l in listings
        if l.price and l.listing_status in ("Active", "Active Under Contract")
    ]
    return min(active_prices) if active_prices else 0