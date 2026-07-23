"""
Phase 6: Integrated LUFS loudness measurement using pyloudnorm.

STUB_AUDIO=true: return -18.0 (typical broadcast level).
"""

from __future__ import annotations

import asyncio
import os

_STUB = os.environ.get("STUB_AUDIO", "").lower() in ("1", "true", "yes")


async def measure_lufs(wav_path: str) -> float:
    """
    Measure integrated LUFS loudness of a WAV file.

    Args:
        wav_path: Path to a WAV file.

    Returns:
        Negative float representing integrated LUFS (e.g. -18.3).
        Returns -18.0 in stub mode.
    """
    await asyncio.sleep(0)  # honour async contract

    if _STUB:
        return -18.0

    # --- Real pyloudnorm path ---
    import soundfile as sf  # type: ignore
    import pyloudnorm as pyln  # type: ignore

    data, rate = sf.read(wav_path)
    meter = pyln.Meter(rate)
    loudness: float = meter.integrated_loudness(data)
    return float(loudness)
