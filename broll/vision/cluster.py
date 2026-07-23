"""
Phase 10 — Face clustering: group FaceTrack objects into PersonRecord identities.

Pure function — no model loading, no stub guard needed.
Algorithm: deduplicate by person_id already assigned in FaceTrack.
"""
from __future__ import annotations

from typing import Any


def cluster_faces(
    face_tracks: list[Any],   # list[FaceTrack]
    project_id: str,
    client_id: str,
    similarity_threshold: float = 0.5,
) -> list[Any]:               # list[PersonRecord]
    """
    Cluster face tracks into PersonRecord identities.

    Algorithm: naive distance-based clustering — each unique person_id in face_tracks
    becomes one PersonRecord. person_id is already set in FaceTrack; use it directly.

    Returns a deduplicated list of PersonRecord (one per unique person_id).
    """
    from broll.memory.schemas import PersonRecord  # noqa: PLC0415

    seen: dict[str, Any] = {}

    for track in face_tracks:
        pid = track.person_id
        if pid not in seen:
            seen[pid] = PersonRecord(
                person_id=pid,
                project_id=project_id,
                client_id=client_id,
                label=None,
                embedding_mean=[0.0] * 128,  # placeholder — no real embeddings in stub
                appearance_count=1,
            )
        else:
            # Increment appearance count for repeated person
            existing = seen[pid]
            seen[pid] = PersonRecord(
                person_id=existing.person_id,
                project_id=existing.project_id,
                client_id=existing.client_id,
                label=existing.label,
                embedding_mean=existing.embedding_mean,
                appearance_count=existing.appearance_count + 1,
            )

    return list(seen.values())
