"""
Phase 6: Room tone measurement — identify quietest 2-second window.

STUB_AUDIO=true: return -42.0.
"""

from __future__ import annotations

import asyncio
import math
import os
import struct
import wave

_STUB = os.environ.get("STUB_AUDIO", "").lower() in ("1", "true", "yes")

_WINDOW_S = 2.0  # seconds


async def measure_room_tone(wav_path: str) -> float:
    """
    Scan WAV in 2-second windows, find the minimum-RMS window, return its dB level.

    Args:
        wav_path: Path to a WAV file.

    Returns:
        Negative float in dBFS representing the quietest 2-second window.
        Returns -42.0 in stub mode.
    """
    await asyncio.sleep(0)  # honour async contract

    if _STUB:
        return -42.0

    # --- Real path: pure Python / wave stdlib ---
    with wave.open(wav_path, "r") as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        framerate = wf.getframerate()
        n_frames = wf.getnframes()

        window_frames = int(_WINDOW_S * framerate)
        if window_frames <= 0 or n_frames == 0:
            return -42.0

        min_rms: float = float("inf")

        # Read all frames once
        raw = wf.readframes(n_frames)

    # Decode samples (16-bit assumed; handle 8-bit / 24-bit gracefully)
    if sampwidth == 2:
        fmt = f"{n_frames * n_channels}h"
        samples = struct.unpack(fmt, raw)
        max_val = 32768.0
    elif sampwidth == 1:
        fmt = f"{n_frames * n_channels}B"
        samples = struct.unpack(fmt, raw)
        samples = tuple(s - 128 for s in samples)
        max_val = 128.0
    else:
        # Fallback: treat as 16-bit
        n_samples = len(raw) // 2
        fmt = f"{n_samples}h"
        samples = struct.unpack(fmt, raw[: n_samples * 2])
        max_val = 32768.0

    # Mix down to mono if stereo
    if n_channels > 1:
        mono = [
            sum(samples[i * n_channels + ch] for ch in range(n_channels)) / n_channels
            for i in range(n_frames)
        ]
    else:
        mono = list(samples[:n_frames])

    # Slide 2-second windows
    step = max(1, window_frames // 4)  # 75% overlap for finer resolution
    i = 0
    while i + window_frames <= len(mono):
        window = mono[i : i + window_frames]
        rms = math.sqrt(sum(s * s for s in window) / len(window))
        if rms < min_rms:
            min_rms = rms
        i += step

    if min_rms <= 0 or min_rms == float("inf"):
        return -96.0  # digital silence

    db = 20.0 * math.log10(min_rms / max_val)
    return float(db)
