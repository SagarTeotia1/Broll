"""
Phase 6: Voice Activity Detection using Silero VAD.

STUB_AUDIO=true: returns synthetic AudioVAD without loading any models.
Real path: silero-vad in ONNX mode on CPU.
"""

from __future__ import annotations

import asyncio
import os
from typing import List, Tuple

from broll.memory.schemas import AudioVAD

_STUB = os.environ.get("STUB_AUDIO", "").lower() in ("1", "true", "yes")

_MODEL = None  # lazy-loaded in real mode


def _get_model():
    global _MODEL
    if _MODEL is None:
        import torch  # type: ignore
        _MODEL, _utils = torch.hub.load(  # type: ignore
            repo_or_dir="snakers4/silero-vad",
            model="silero_vad",
            force_reload=False,
            onnx=True,
        )
    return _MODEL


async def run_vad(wav_path: str) -> AudioVAD:
    """
    Run Silero VAD on a WAV file and return AudioVAD with speech segments.

    Args:
        wav_path: Path to a mono 16kHz WAV file.

    Returns:
        AudioVAD with segments list and derived speech_fraction.
    """
    await asyncio.sleep(0)  # honour async contract

    if _STUB:
        # Synthetic output: ~60% speech across a 5-second clip
        segments: List[Tuple[float, float]] = [
            (0.3, 1.5),
            (2.0, 3.8),
            (4.2, 4.9),
        ]
        return AudioVAD(
            segments=segments,
            model_id="silero_vad_stub",
        )

    # --- Real ONNX path ---
    import torchaudio  # type: ignore

    model = _get_model()

    waveform, sample_rate = torchaudio.load(wav_path)
    if sample_rate != 16000:
        waveform = torchaudio.functional.resample(waveform, sample_rate, 16000)
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)

    speech_timestamps = model.get_speech_timestamps(
        waveform.squeeze(0),
        model,
        sampling_rate=16000,
        return_seconds=True,
    )

    segments = [(s["start"], s["end"]) for s in speech_timestamps]
    return AudioVAD(
        segments=segments,
        model_id="silero_vad_onnx",
    )


def speech_fraction(vad: AudioVAD, total_duration: float) -> float:
    """Compute fraction of total_duration covered by speech segments."""
    if total_duration <= 0:
        return 0.0
    speech_s = sum(end - start for start, end in vad.segments)
    return min(1.0, speech_s / total_duration)
