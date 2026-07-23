"""
Phase 6: Audio event classification using PANNs (or stub).

Gate: ENABLE_AUDIO_EVENTS=true env var — if not set, return [].
STUB_AUDIO=true: always return [].
"""

from __future__ import annotations

import asyncio
import os
from typing import List

from broll.memory.schemas import AudioEvent

_STUB = os.environ.get("STUB_AUDIO", "").lower() in ("1", "true", "yes")
_ENABLED = os.environ.get("ENABLE_AUDIO_EVENTS", "").lower() in ("1", "true", "yes")


async def classify_events(wav_path: str) -> List[AudioEvent]:
    """
    Classify audio events in a WAV file using PANNs.

    Returns an empty list if STUB_AUDIO=true or ENABLE_AUDIO_EVENTS is not set.

    Args:
        wav_path: Path to a WAV file.

    Returns:
        List of AudioEvent (may be empty).
    """
    await asyncio.sleep(0)  # honour async contract

    if _STUB or not _ENABLED:
        return []

    # --- Real PANNs path ---
    # Requires: pip install panns-inference
    import librosa  # type: ignore
    from panns_inference import AudioTagging  # type: ignore

    at = AudioTagging(checkpoint_path=None, device="cpu")
    y, sr = librosa.load(wav_path, sr=32000, mono=True)
    audio = y[None, :]  # shape (1, samples)
    _, clipwise_output = at.inference(audio)

    # Map top-5 predictions to AudioEvent
    top_indices = clipwise_output[0].argsort()[::-1][:5]
    events: List[AudioEvent] = []
    for idx in top_indices:
        confidence = float(clipwise_output[0][idx])
        if confidence < 0.1:
            continue
        # PANNs returns index; without a label map we default to "unknown"
        event_type = "unknown"
        events.append(
            AudioEvent(
                event_type=event_type,  # type: ignore[arg-type]
                start=0.0,
                end=float(len(y)) / sr,
                confidence=confidence,
            )
        )
    return events
