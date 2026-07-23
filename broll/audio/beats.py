"""
Phase 6: Beat tracking using librosa.

STUB_AUDIO=true: returns synthetic BeatGrid without loading librosa.
Only runs on clips where VAD detects < 20% speech content.
"""

from __future__ import annotations

import asyncio
import os
from typing import Optional

from broll.memory.schemas import BeatGrid

_STUB = os.environ.get("STUB_AUDIO", "").lower() in ("1", "true", "yes")


async def run_beat_tracking(wav_path: str) -> Optional[BeatGrid]:
    """
    Run librosa beat tracking on a WAV file.

    Should only be called when speech_fraction < 0.20 (caller's responsibility).

    Args:
        wav_path: Path to a WAV file.

    Returns:
        BeatGrid or None if beat detection fails / no clear tempo found.
    """
    await asyncio.sleep(0)  # honour async contract

    if _STUB:
        # Synthetic 120 BPM grid over a 5-second clip
        bpm = 120.0
        beat_interval = 60.0 / bpm  # 0.5s per beat
        beats = [round(i * beat_interval, 4) for i in range(10)]  # 0.0 … 4.5s
        downbeats = [beats[i] for i in range(0, len(beats), 4)]    # every 4th beat
        return BeatGrid(
            bpm=bpm,
            downbeats=downbeats,
            beats=beats,
        )

    # --- Real librosa path ---
    import librosa  # type: ignore

    y, sr = librosa.load(wav_path, sr=None, mono=True)
    tempo, beat_frames = librosa.beat.beat_track(y=y, sr=sr, units="frames")
    beat_times: list[float] = librosa.frames_to_time(beat_frames, sr=sr).tolist()

    if not beat_times:
        return None

    bpm_val: float = float(tempo) if not hasattr(tempo, "__len__") else float(tempo[0])

    # Downbeats: every 4th beat (simple heuristic — no downbeat model)
    downbeats_val = [beat_times[i] for i in range(0, len(beat_times), 4)]

    return BeatGrid(
        bpm=bpm_val,
        downbeats=downbeats_val,
        beats=beat_times,
    )
