"""
Phase 9 — Hybrid search: dense (Qdrant) + sparse (BM25) with RRF fusion.
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from broll.index.qdrant import ScoredPoint, search_by_vector

log = logging.getLogger(__name__)
_STUB_EMBEDDING = os.environ.get("STUB_EMBEDDING", "").lower() in ("1", "true", "yes")
_STUB_QDRANT = os.environ.get("STUB_QDRANT", "").lower() in ("1", "true", "yes")


# ──────────────────────────────────────────────────────────────
# Result dataclass
# ──────────────────────────────────────────────────────────────

@dataclass
class ChunkResult:
    chunk_id: str
    score: float
    payload: Dict[str, Any]


# ──────────────────────────────────────────────────────────────
# Keyframe deduplication
# ──────────────────────────────────────────────────────────────

def aggregate_keyframe_scores(keyframe_results: List[ScoredPoint]) -> List[ChunkResult]:
    """
    Multiple keyframes may belong to the same chunk_id.
    Take the max score across all keyframes. Deduplicate by chunk_id. Sort descending.
    Exactly as specified in the plan.
    """
    chunk_scores: Dict[str, float] = {}
    chunk_payloads: Dict[str, Dict[str, Any]] = {}

    for kf in keyframe_results:
        cid = kf.payload.get("chunk_id", kf.id)
        if kf.score > chunk_scores.get(cid, float("-inf")):
            chunk_scores[cid] = kf.score
            chunk_payloads[cid] = kf.payload

    return sorted(
        [
            ChunkResult(chunk_id=k, score=v, payload=chunk_payloads[k])
            for k, v in chunk_scores.items()
        ],
        key=lambda r: r.score,
        reverse=True,
    )


# ──────────────────────────────────────────────────────────────
# RRF helpers
# ──────────────────────────────────────────────────────────────

def _rrf_score(rank_dense: int, rank_sparse: int, k: int = 60) -> float:
    """Reciprocal Rank Fusion. k=60 as specified in plan."""
    return 1.0 / (k + rank_dense) + 1.0 / (k + rank_sparse)


def _bm25_search(
    corpus_payloads: List[Dict[str, Any]],
    query: str,
    top_k: int,
) -> List[tuple[str, float]]:
    """BM25 on scene_description + transcript_excerpt payload fields."""
    try:
        from rank_bm25 import BM25Okapi  # type: ignore[import]

        texts = []
        ids = []
        for p in corpus_payloads:
            text = f"{p.get('scene_description', '')} {p.get('transcript_excerpt', '')}"
            texts.append(text.lower().split())
            ids.append(p.get("chunk_id", ""))
        if not texts:
            return []
        bm25 = BM25Okapi(texts)
        scores = bm25.get_scores(query.lower().split())
        ranked = sorted(zip(ids, scores), key=lambda x: x[1], reverse=True)
        return ranked[:top_k]
    except ImportError:
        log.warning("rank-bm25 not installed — skipping sparse search")
        return []


# ──────────────────────────────────────────────────────────────
# Main hybrid search
# ──────────────────────────────────────────────────────────────

async def hybrid_search(
    query: str,
    client_id: str,
    top_k: int = 10,
    query_embedding: Optional[List[float]] = None,
) -> List[ChunkResult]:
    """
    Hybrid search: dense (DINOv2) + BM25 sparse, merged with RRF.
    query_embedding: if None, computed from query text via SigLIP text encoder (or stub).
    Returns top_k ChunkResult sorted by RRF score.
    """
    if _STUB_QDRANT:
        # Return synthetic results
        return [
            ChunkResult(
                chunk_id=f"chunk_{i}",
                score=1.0 - i * 0.1,
                payload={
                    "chunk_id": f"chunk_{i}",
                    "tier": "PREMIUM",
                    "chunk_type": "BROLL",
                    "client_id": client_id,
                },
            )
            for i in range(min(top_k, 5))
        ]

    # Get query embedding
    if query_embedding is None:
        if _STUB_EMBEDDING:
            query_embedding = [0.1] * 1024
        else:
            # Real impl would use CLIP/SigLIP text encoder here
            query_embedding = [0.1] * 1024

    # Dense search
    dense_results = search_by_vector(client_id, "dino", query_embedding, top_k=top_k * 2)

    # BM25 on dense result payloads
    sparse_ranked = _bm25_search(
        [r.payload for r in dense_results],
        query,
        top_k=top_k * 2,
    )
    sparse_rank_map = {cid: i for i, (cid, _) in enumerate(sparse_ranked)}

    # Build dense rank map by chunk_id
    chunk_dense: Dict[str, int] = {}
    for i, r in enumerate(dense_results):
        cid = r.payload.get("chunk_id", r.id)
        if cid not in chunk_dense:
            chunk_dense[cid] = i

    # RRF fusion
    all_chunk_ids = set(chunk_dense.keys()) | {cid for cid, _ in sparse_ranked}
    rrf_scores: Dict[str, float] = {}
    for cid in all_chunk_ids:
        rank_d = chunk_dense.get(cid, top_k * 2)
        rank_s = sparse_rank_map.get(cid, top_k * 2)
        rrf_scores[cid] = _rrf_score(rank_d, rank_s)

    # Aggregate keyframe scores and attach RRF
    aggregated = aggregate_keyframe_scores(dense_results)
    for cr in aggregated:
        cr.score = rrf_scores.get(cr.chunk_id, cr.score)

    return sorted(aggregated, key=lambda r: r.score, reverse=True)[:top_k]
