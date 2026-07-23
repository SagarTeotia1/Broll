"""
Phase 9 — Qdrant vector store wrapper.
STUB_QDRANT=true: all operations are no-ops or return synthetic results.
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

log = logging.getLogger(__name__)
_STUB = os.environ.get("STUB_QDRANT", "").lower() in ("1", "true", "yes")


# ──────────────────────────────────────────────────────────────
# Collection naming convention from plan spec
# ──────────────────────────────────────────────────────────────

def dino_collection(client_id: str) -> str:
    return f"broll_{client_id}_dino"


def siglip_collection(client_id: str) -> str:
    return f"broll_{client_id}_siglip"


# ──────────────────────────────────────────────────────────────
# Result dataclass
# ──────────────────────────────────────────────────────────────

@dataclass
class ScoredPoint:
    id: str
    score: float
    payload: Dict[str, Any]


# ──────────────────────────────────────────────────────────────
# Client factory
# ──────────────────────────────────────────────────────────────

def get_qdrant_client() -> Optional[Any]:
    if _STUB:
        return None
    from qdrant_client import QdrantClient  # type: ignore[import]

    url = os.environ.get("QDRANT_URL", "http://localhost:6333")
    api_key = os.environ.get("QDRANT_API_KEY")
    return QdrantClient(url=url, api_key=api_key)


# ──────────────────────────────────────────────────────────────
# Collection management
# ──────────────────────────────────────────────────────────────

def ensure_collection(client_id: str, embedding_space: str, dim: int) -> None:
    """Create collection if not exists. embedding_space: 'dino' or 'siglip'."""
    if _STUB:
        return
    from qdrant_client.models import Distance, VectorParams  # type: ignore[import]

    client = get_qdrant_client()
    name = dino_collection(client_id) if embedding_space == "dino" else siglip_collection(client_id)
    if not client.collection_exists(name):  # type: ignore[union-attr]
        client.create_collection(  # type: ignore[union-attr]
            collection_name=name,
            vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
            on_disk_payload=True,
        )


# ──────────────────────────────────────────────────────────────
# Vector upsert
# ──────────────────────────────────────────────────────────────

def upsert_keyframe_vector(
    client_id: str,
    embedding_space: str,
    point_id: str,
    vector: List[float],
    payload: Dict[str, Any],
) -> None:
    """
    Upsert one keyframe vector.
    payload matches the Qdrant vector payload schema from plan.
    """
    if _STUB:
        log.debug("STUB: upsert_keyframe_vector %s/%s", embedding_space, point_id)
        return
    from qdrant_client.models import PointStruct  # type: ignore[import]

    client = get_qdrant_client()
    name = dino_collection(client_id) if embedding_space == "dino" else siglip_collection(client_id)
    client.upsert(  # type: ignore[union-attr]
        collection_name=name,
        points=[PointStruct(id=point_id, vector=vector, payload=payload)],
    )


# ──────────────────────────────────────────────────────────────
# Vector search
# ──────────────────────────────────────────────────────────────

def search_by_vector(
    client_id: str,
    embedding_space: str,
    query_vector: List[float],
    top_k: int = 10,
) -> List[ScoredPoint]:
    """Dense vector search."""
    if _STUB:
        return [
            ScoredPoint(
                id=f"stub_{i}",
                score=1.0 - i * 0.1,
                payload={
                    "chunk_id": f"chunk_{i}",
                    "keyframe_index": 0,
                    "tc_in": float(i),
                    "tc_out": float(i + 5),
                    "chunk_type": "BROLL",
                    "tier": "STANDARD",
                    "client_id": client_id,
                },
            )
            for i in range(min(top_k, 5))
        ]
    from qdrant_client.models import SearchRequest  # type: ignore[import]  # noqa: F401

    client = get_qdrant_client()
    name = dino_collection(client_id) if embedding_space == "dino" else siglip_collection(client_id)
    results = client.search(  # type: ignore[union-attr]
        collection_name=name,
        query_vector=query_vector,
        limit=top_k,
        with_payload=True,
    )
    return [
        ScoredPoint(id=str(r.id), score=r.score, payload=r.payload or {})
        for r in results
    ]


# ──────────────────────────────────────────────────────────────
# Deletion
# ──────────────────────────────────────────────────────────────

def delete_chunk_vectors(client_id: str, chunk_id: str) -> None:
    """Delete all keyframe vectors for a chunk (both collections)."""
    if _STUB:
        return
    from qdrant_client.models import Filter, FieldCondition, MatchValue  # type: ignore[import]

    client = get_qdrant_client()
    for name in [dino_collection(client_id), siglip_collection(client_id)]:
        client.delete(  # type: ignore[union-attr]
            collection_name=name,
            points_selector=Filter(
                must=[FieldCondition(key="chunk_id", match=MatchValue(value=chunk_id))]
            ),
        )
