"""
Phase 9 — Retrieval test suite.
All tests run with STUB_EMBEDDING=true STUB_QDRANT=true.
No GPU, no Qdrant server, no model downloads required.
"""
from __future__ import annotations

import os

# Must be set before any broll imports so stub flags are picked up at module load.
os.environ["STUB_EMBEDDING"] = "true"
os.environ["STUB_QDRANT"] = "true"

import asyncio

import pytest

# ──────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────

def run_async(coro):
    """Run a coroutine in a fresh event loop (avoids pytest-asyncio dependency)."""
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.close()


# ──────────────────────────────────────────────────────────────
# 1. DINOv2 embedding dimension
# ──────────────────────────────────────────────────────────────

def test_dino_embedding_dim():
    from broll.vision.dino import embed_keyframe, EMBEDDING_DIM

    result = embed_keyframe("some/fake/path.jpg")
    assert isinstance(result, list), "embed_keyframe must return a list"
    assert len(result) == EMBEDDING_DIM == 1024, (
        f"Expected 1024-dim embedding, got {len(result)}"
    )


# ──────────────────────────────────────────────────────────────
# 2. SigLIP embedding dimension
# ──────────────────────────────────────────────────────────────

def test_siglip_embedding_dim():
    from broll.vision.siglip import embed_keyframe, EMBEDDING_DIM

    result = embed_keyframe("some/fake/path.jpg")
    assert isinstance(result, list), "embed_keyframe must return a list"
    assert len(result) == EMBEDDING_DIM == 1152, (
        f"Expected 1152-dim embedding, got {len(result)}"
    )


# ──────────────────────────────────────────────────────────────
# 3. DINOv2 stub is deterministic
# ──────────────────────────────────────────────────────────────

def test_dino_stub_is_deterministic():
    from broll.vision.dino import embed_keyframe

    path = "test/image_001.jpg"
    first = embed_keyframe(path)
    second = embed_keyframe(path)
    assert first == second, "DINO stub must return identical embedding for same path"


# ──────────────────────────────────────────────────────────────
# 4. SigLIP stub is deterministic
# ──────────────────────────────────────────────────────────────

def test_siglip_stub_is_deterministic():
    from broll.vision.siglip import embed_keyframe

    path = "test/image_001.jpg"
    first = embed_keyframe(path)
    second = embed_keyframe(path)
    assert first == second, "SigLIP stub must return identical embedding for same path"


# ──────────────────────────────────────────────────────────────
# 5. Qdrant upsert is a no-op in stub mode
# ──────────────────────────────────────────────────────────────

def test_qdrant_upsert_stub_noop():
    from broll.index.qdrant import upsert_keyframe_vector

    # Should not raise any exception
    upsert_keyframe_vector(
        client_id="test_client",
        embedding_space="dino",
        point_id="point_001",
        vector=[0.1] * 1024,
        payload={"chunk_id": "chunk_001", "tier": "STANDARD"},
    )


# ──────────────────────────────────────────────────────────────
# 6. Qdrant search returns ScoredPoints in stub mode
# ──────────────────────────────────────────────────────────────

def test_qdrant_search_stub_returns_results():
    from broll.index.qdrant import search_by_vector, ScoredPoint

    results = search_by_vector(
        client_id="test_client",
        embedding_space="dino",
        query_vector=[0.1] * 1024,
        top_k=5,
    )
    assert isinstance(results, list), "search_by_vector must return a list"
    assert len(results) > 0, "Stub must return at least one result"
    for r in results:
        assert isinstance(r, ScoredPoint), f"Each result must be a ScoredPoint, got {type(r)}"
        assert isinstance(r.id, str)
        assert isinstance(r.score, float)
        assert isinstance(r.payload, dict)


# ──────────────────────────────────────────────────────────────
# 7. aggregate_keyframe_scores deduplicates by chunk_id
# ──────────────────────────────────────────────────────────────

def test_aggregate_keyframe_scores_deduplicates():
    from broll.index.qdrant import ScoredPoint
    from broll.index.hybrid_search import aggregate_keyframe_scores

    keyframe_results = [
        ScoredPoint(id="kf_1", score=0.9, payload={"chunk_id": "chunk_A", "tier": "PREMIUM"}),
        ScoredPoint(id="kf_2", score=0.7, payload={"chunk_id": "chunk_A", "tier": "PREMIUM"}),
        ScoredPoint(id="kf_3", score=0.5, payload={"chunk_id": "chunk_B", "tier": "STANDARD"}),
    ]

    results = aggregate_keyframe_scores(keyframe_results)
    chunk_ids = [r.chunk_id for r in results]

    assert len(results) == 2, f"Expected 2 unique chunks, got {len(results)}"
    assert "chunk_A" in chunk_ids
    assert "chunk_B" in chunk_ids


# ──────────────────────────────────────────────────────────────
# 8. aggregate_keyframe_scores takes max score (not sum)
# ──────────────────────────────────────────────────────────────

def test_aggregate_keyframe_scores_takes_max():
    from broll.index.qdrant import ScoredPoint
    from broll.index.hybrid_search import aggregate_keyframe_scores

    keyframe_results = [
        ScoredPoint(id="kf_1", score=0.9, payload={"chunk_id": "chunk_A"}),
        ScoredPoint(id="kf_2", score=0.3, payload={"chunk_id": "chunk_A"}),
    ]

    results = aggregate_keyframe_scores(keyframe_results)
    assert len(results) == 1
    assert results[0].chunk_id == "chunk_A"
    assert results[0].score == pytest.approx(0.9), (
        f"Expected max score 0.9, got {results[0].score}"
    )


# ──────────────────────────────────────────────────────────────
# 9. hybrid_search returns ChunkResult list in stub mode
# ──────────────────────────────────────────────────────────────

def test_hybrid_search_stub_returns_chunk_results():
    from broll.index.hybrid_search import hybrid_search, ChunkResult

    results = run_async(hybrid_search(query="interview in studio", client_id="client_x"))
    assert isinstance(results, list), "hybrid_search must return a list"
    assert len(results) > 0, "Stub must return at least one ChunkResult"
    for r in results:
        assert isinstance(r, ChunkResult), f"Each result must be ChunkResult, got {type(r)}"
        assert isinstance(r.chunk_id, str)
        assert isinstance(r.score, float)
        assert isinstance(r.payload, dict)


# ──────────────────────────────────────────────────────────────
# 10. hybrid_search stub results are sorted by score descending
# ──────────────────────────────────────────────────────────────

def test_hybrid_search_stub_sorted_by_score():
    from broll.index.hybrid_search import hybrid_search

    results = run_async(hybrid_search(query="outdoor celebration", client_id="client_y"))
    assert len(results) >= 2, "Need at least 2 results to check ordering"
    scores = [r.score for r in results]
    assert scores == sorted(scores, reverse=True), (
        f"Results must be sorted by score descending, got {scores}"
    )


# ──────────────────────────────────────────────────────────────
# 11. retrieve_chunks applies tier filter
# ──────────────────────────────────────────────────────────────

def test_retrieve_chunks_applies_tier_filter():
    from broll.edit.retrieve import retrieve_chunks

    # Stub mode returns tier=PREMIUM for all results.
    # Filter for STANDARD — should return nothing.
    results = run_async(
        retrieve_chunks(
            query="product launch",
            client_id="client_z",
            top_k=10,
            filters={"tier": "STANDARD"},
        )
    )
    for r in results:
        assert r.payload.get("tier") == "STANDARD", (
            f"Tier filter not applied: got tier={r.payload.get('tier')}"
        )


# ──────────────────────────────────────────────────────────────
# 12. retrieve_chunks respects top_k
# ──────────────────────────────────────────────────────────────

def test_retrieve_chunks_top_k_respected():
    from broll.edit.retrieve import retrieve_chunks

    top_k = 2
    results = run_async(
        retrieve_chunks(query="keynote speech", client_id="client_a", top_k=top_k)
    )
    assert len(results) <= top_k, (
        f"retrieve_chunks must return <= top_k={top_k} results, got {len(results)}"
    )


# ──────────────────────────────────────────────────────────────
# 13. Collection names follow broll_{client_id}_{space} convention
# ──────────────────────────────────────────────────────────────

def test_collection_names_follow_convention():
    from broll.index.qdrant import dino_collection, siglip_collection

    client_id = "acme_corp"
    assert dino_collection(client_id) == "broll_acme_corp_dino", (
        f"Unexpected dino collection name: {dino_collection(client_id)}"
    )
    assert siglip_collection(client_id) == "broll_acme_corp_siglip", (
        f"Unexpected siglip collection name: {siglip_collection(client_id)}"
    )


# ──────────────────────────────────────────────────────────────
# 14. RRF score decreases as rank increases
# ──────────────────────────────────────────────────────────────

def test_rrf_score_decreases_with_rank():
    from broll.index.hybrid_search import _rrf_score

    # For fixed sparse rank, higher dense rank → lower RRF score
    score_rank_1 = _rrf_score(rank_dense=1, rank_sparse=1)
    score_rank_5 = _rrf_score(rank_dense=5, rank_sparse=1)
    score_rank_10 = _rrf_score(rank_dense=10, rank_sparse=1)

    assert score_rank_1 > score_rank_5 > score_rank_10, (
        f"RRF score must decrease with rank: {score_rank_1} > {score_rank_5} > {score_rank_10}"
    )
