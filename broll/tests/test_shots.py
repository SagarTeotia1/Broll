"""
Phase 7 — Tests for shot boundary detection and chunk conversion.
All tests pass with STUB_SHOTS=true or STUB_VLM=true.
"""
from __future__ import annotations

from broll.planner.shots import (
    ShotBoundary,
    detect_shot_boundaries,
    boundaries_to_chunks,
)
from broll.planner.chunker import classify_montage


def test_stub_returns_shot_boundaries():
    """detect_shot_boundaries returns non-empty list of ShotBoundary in stub mode."""
    boundaries = detect_shot_boundaries("fake/path/proxy.mp4")
    assert isinstance(boundaries, list)
    assert len(boundaries) > 0
    assert all(isinstance(b, ShotBoundary) for b in boundaries)


def test_shot_boundaries_have_timestamps():
    """Each ShotBoundary has timestamp_s > 0."""
    boundaries = detect_shot_boundaries("fake/path/proxy.mp4")
    for b in boundaries:
        assert b.timestamp_s > 0, f"Expected timestamp_s > 0, got {b.timestamp_s}"


def test_shot_boundaries_have_confidence():
    """Each ShotBoundary has confidence in [0, 1]."""
    boundaries = detect_shot_boundaries("fake/path/proxy.mp4")
    for b in boundaries:
        assert 0.0 <= b.confidence <= 1.0, (
            f"Expected confidence in [0, 1], got {b.confidence}"
        )


def test_boundaries_to_chunks_covers_full_duration():
    """Output chunks span exactly 0.0 to video_duration."""
    boundaries = [
        ShotBoundary(timestamp_s=3.0, confidence=0.9),
        ShotBoundary(timestamp_s=7.0, confidence=0.85),
    ]
    duration = 15.0
    chunks = boundaries_to_chunks(boundaries, duration)
    assert chunks[0][0] == 0.0
    assert chunks[-1][1] == duration


def test_boundaries_to_chunks_merges_short_chunks():
    """Chunks shorter than min_chunk_s are merged with the preceding chunk."""
    # boundary at 5.0 and 5.3 creates a chunk (5.0, 5.3) of 0.3s < min_chunk_s=1.0
    # since merged already has (0.0, 5.0), the short chunk merges into it → (0.0, 5.3)
    boundaries = [
        ShotBoundary(timestamp_s=5.0, confidence=0.9),
        ShotBoundary(timestamp_s=5.3, confidence=0.88),
    ]
    duration = 10.0
    chunks = boundaries_to_chunks(boundaries, duration, min_chunk_s=1.0)
    # (5.0, 5.3) should be merged into (0.0, 5.0) → (0.0, 5.3)
    # resulting in 2 chunks: (0.0, 5.3) and (5.3, 10.0)
    assert len(chunks) == 2
    # First chunk should start at 0.0
    assert chunks[0][0] == 0.0
    # Last chunk should end at duration
    assert chunks[-1][1] == duration
    # No chunk should be shorter than min_chunk_s after merging
    for tc_in, tc_out in chunks:
        assert tc_out - tc_in >= 1.0, f"Chunk ({tc_in}, {tc_out}) is shorter than min_chunk_s=1.0"


def test_boundaries_to_chunks_empty_returns_full_clip():
    """No boundaries → single chunk covering entire duration."""
    chunks = boundaries_to_chunks([], video_duration=20.0)
    assert len(chunks) == 1
    assert chunks[0] == (0.0, 20.0)


def test_classify_montage_true_for_rapid_cuts():
    """Many closely-spaced shots classify as MONTAGE."""
    # Average inter-shot interval = 1.0s < 3.0s threshold
    shots = [
        ShotBoundary(timestamp_s=1.0, confidence=0.9),
        ShotBoundary(timestamp_s=2.0, confidence=0.9),
        ShotBoundary(timestamp_s=3.0, confidence=0.9),
        ShotBoundary(timestamp_s=4.0, confidence=0.9),
        ShotBoundary(timestamp_s=5.0, confidence=0.9),
    ]
    assert classify_montage(shots) is True


def test_classify_montage_false_for_sparse_cuts():
    """Few widely-spaced shots do not classify as MONTAGE."""
    # Average inter-shot interval = 10.0s > 3.0s threshold
    shots = [
        ShotBoundary(timestamp_s=10.0, confidence=0.9),
        ShotBoundary(timestamp_s=20.0, confidence=0.9),
        ShotBoundary(timestamp_s=30.0, confidence=0.9),
    ]
    # Only 3 shots → len(shots) < 4 → returns False
    assert classify_montage(shots) is False
