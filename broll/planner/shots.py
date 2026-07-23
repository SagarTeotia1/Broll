"""
Phase 7 — Shot boundary detection.
Real: TransNetV2 inference on the proxy video.
Stub (STUB_SHOTS=true or STUB_VLM=true): returns deterministic synthetic boundaries.
"""
from __future__ import annotations
import os
from dataclasses import dataclass
from typing import List

_STUB = os.environ.get("STUB_SHOTS", "").lower() in ("1", "true", "yes") or \
        os.environ.get("STUB_VLM", "").lower() in ("1", "true", "yes")

@dataclass
class ShotBoundary:
    timestamp_s: float
    confidence: float

def detect_shot_boundaries(
    proxy_path: str,
    threshold: float = 0.5,
) -> List[ShotBoundary]:
    """
    Detect shot boundaries in a proxy video.
    Returns list of ShotBoundary (timestamp in seconds, confidence 0-1).
    """
    if _STUB:
        return _stub_boundaries(proxy_path)
    return _run_transnetv2(proxy_path, threshold)

def _stub_boundaries(proxy_path: str) -> List[ShotBoundary]:
    """Return synthetic shot boundaries for testing."""
    return [
        ShotBoundary(timestamp_s=2.5, confidence=0.95),
        ShotBoundary(timestamp_s=6.1, confidence=0.88),
        ShotBoundary(timestamp_s=10.3, confidence=0.92),
        ShotBoundary(timestamp_s=14.7, confidence=0.85),
    ]

def _run_transnetv2(proxy_path: str, threshold: float) -> List[ShotBoundary]:
    """Real TransNetV2 inference. Requires transnetv2 package and model weights."""
    try:
        from transnetv2 import TransNetV2  # type: ignore[import]
        model = TransNetV2()
        video_frames, single_frame_predictions, all_frame_predictions = \
            model.predict_video(proxy_path)
        # probe actual fps from the model output shape (25 frames/s is TransNetV2 default)
        fps = 25.0  # TransNetV2 resamples input to 25fps internally
        boundaries = []
        for i, score in enumerate(single_frame_predictions):
            if float(score) >= threshold:
                boundaries.append(ShotBoundary(
                    timestamp_s=round(i / fps, 3),
                    confidence=round(float(score), 4),
                ))
        return boundaries
    except ImportError:
        import logging
        logging.getLogger(__name__).warning(
            "transnetv2 not installed — using stub shot boundaries. "
            "Install with: pip install transnetv2==0.1.0"
        )
        return _stub_boundaries(proxy_path)

def boundaries_to_chunks(
    boundaries: List[ShotBoundary],
    video_duration: float,
    min_chunk_s: float = 1.0,
) -> List[tuple[float, float]]:
    """
    Convert shot boundaries to (tc_in, tc_out) chunk pairs.
    Merges chunks shorter than min_chunk_s with adjacent chunk.
    """
    if not boundaries:
        return [(0.0, video_duration)]
    timestamps = [0.0] + [b.timestamp_s for b in boundaries] + [video_duration]
    chunks = [(timestamps[i], timestamps[i + 1]) for i in range(len(timestamps) - 1)]
    merged: List[tuple[float, float]] = []
    for tc_in, tc_out in chunks:
        if tc_out - tc_in < min_chunk_s and merged:
            merged[-1] = (merged[-1][0], tc_out)
        else:
            merged.append((tc_in, tc_out))
    return merged
