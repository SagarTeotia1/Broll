"""
Phase 7 — Tests for the shot-aligned chunker.
All tests pass with STUB_SHOTS=true or STUB_VLM=true.
"""
from __future__ import annotations

from broll.memory.schemas import ChunkNode, ProvenanceBlock
from broll.planner.chunker import chunk_video
from broll.planner.shots import ShotBoundary


def _make_chunks(video_duration: float = 20.0) -> list[ChunkNode]:
    return chunk_video(
        proxy_path="fake/proxy.mp4",
        proxy_uri="gs://bucket/fake/proxy.mp4",
        client_id="client_test",
        project_id="project_test",
        task_id="task_test",
        video_duration=video_duration,
    )


def test_chunk_video_returns_chunk_nodes():
    """chunk_video returns a non-empty list of ChunkNode."""
    chunks = _make_chunks()
    assert isinstance(chunks, list)
    assert len(chunks) > 0
    assert all(isinstance(c, ChunkNode) for c in chunks)


def test_chunk_video_chunk_ids_are_unique():
    """No duplicate chunk_ids in the returned list."""
    chunks = _make_chunks()
    ids = [c.chunk_id for c in chunks]
    assert len(ids) == len(set(ids)), "Duplicate chunk_ids found"


def test_chunk_video_montage_type_when_rapid(monkeypatch):
    """When stub returns rapid shot boundaries, chunk_type should be MONTAGE."""
    rapid_shots = [
        ShotBoundary(timestamp_s=float(i), confidence=0.9)
        for i in range(1, 10)  # 9 shots, avg 1s apart → MONTAGE
    ]

    import broll.planner.chunker as chunker_mod
    monkeypatch.setattr(
        chunker_mod, "detect_shot_boundaries", lambda path: rapid_shots
    )

    chunks = chunk_video(
        proxy_path="fake/proxy.mp4",
        proxy_uri="gs://bucket/fake/proxy.mp4",
        client_id="client_test",
        project_id="project_test",
        task_id="task_test",
        video_duration=20.0,
    )
    assert all(c.chunk_type == "MONTAGE" for c in chunks)


def test_chunk_video_unknown_type_when_sparse(monkeypatch):
    """When shot boundaries are sparse, chunk_type should be UNKNOWN."""
    sparse_shots = [
        ShotBoundary(timestamp_s=5.0, confidence=0.9),
        ShotBoundary(timestamp_s=10.0, confidence=0.85),
    ]

    import broll.planner.chunker as chunker_mod
    monkeypatch.setattr(
        chunker_mod, "detect_shot_boundaries", lambda path: sparse_shots
    )

    chunks = chunk_video(
        proxy_path="fake/proxy.mp4",
        proxy_uri="gs://bucket/fake/proxy.mp4",
        client_id="client_test",
        project_id="project_test",
        task_id="task_test",
        video_duration=20.0,
    )
    assert all(c.chunk_type == "UNKNOWN" for c in chunks)


def test_chunk_video_covers_full_duration():
    """tc_in of first chunk = 0.0, tc_out of last chunk = video_duration."""
    duration = 20.0
    chunks = _make_chunks(video_duration=duration)
    assert chunks[0].tc_in == 0.0
    assert chunks[-1].tc_out == duration


def test_chunk_video_each_chunk_has_provenance():
    """Every returned ChunkNode has a non-None provenance block."""
    chunks = _make_chunks()
    for chunk in chunks:
        assert chunk.provenance is not None
        assert isinstance(chunk.provenance, ProvenanceBlock)
