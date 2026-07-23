"""
Phase 9 — Retrieval entry point for the edit brain.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from broll.index.hybrid_search import ChunkResult, hybrid_search

log = logging.getLogger(__name__)


async def retrieve_chunks(
    query: str,
    client_id: str,
    top_k: int = 10,
    filters: Optional[Dict[str, Any]] = None,
) -> List[ChunkResult]:
    """
    Retrieve the most relevant chunks for a query.
    Entry point for edit/brain.py (Phase 11).
    filters: optional dict with keys like 'tier', 'chunk_type', 'min_score'
    """
    results = await hybrid_search(query=query, client_id=client_id, top_k=top_k * 2)

    # Apply filters
    if filters:
        min_score = filters.get("min_score", 0.0)
        tier_filter = filters.get("tier")
        type_filter = filters.get("chunk_type")
        results = [
            r
            for r in results
            if r.score >= min_score
            and (tier_filter is None or r.payload.get("tier") == tier_filter)
            and (type_filter is None or r.payload.get("chunk_type") == type_filter)
        ]

    return results[:top_k]
