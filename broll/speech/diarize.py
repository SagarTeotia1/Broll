"""
Phase 5b — Speaker diarization (stub).

Phase 5b stub: returns a single speaker covering the full file duration.
Full pyannote.audio implementation deferred to Phase 6.

In STUB_ASR mode (env STUB_ASR=true): same stub behaviour (single speaker).
"""

from __future__ import annotations

import asyncio
import os

_STUB_ASR: bool = os.environ.get("STUB_ASR", "").lower() in ("1", "true", "yes")

# Default duration used when the audio file cannot be probed (e.g. fake path in tests)
_FALLBACK_DURATION_S: float = 10.0


async def diarize(
    wav_path: str,
    num_speakers: int | None = None,
) -> list[dict]:
    """
    Run speaker diarization on a WAV file.

    Args:
        wav_path:     Path to a 16 kHz mono WAV file.
        num_speakers: Hint for the expected number of speakers.
                      If None the model infers automatically.

    Returns:
        List of dicts: [{speaker_id: str, start: float, end: float}]

    Phase 5b stub: always returns a single speaker segment covering
    the entire audio duration. Full pyannote.audio diarization ships in Phase 6.
    """
    await asyncio.sleep(0)  # keep async contract

    if _STUB_ASR:
        return _single_speaker_stub(wav_path)

    return await _run_diarization(wav_path, num_speakers)


# ── Stub helper ───────────────────────────────────────────────────────────────

def _get_audio_duration(wav_path: str) -> float:
    """Attempt to read the real duration; fall back to _FALLBACK_DURATION_S."""
    try:
        import soundfile as sf  # type: ignore[import]
        info = sf.info(wav_path)
        return float(info.duration)
    except Exception:
        pass

    try:
        import wave
        with wave.open(wav_path, "rb") as wf:
            frames = wf.getnframes()
            rate = wf.getframerate()
            return float(frames) / rate
    except Exception:
        pass

    return _FALLBACK_DURATION_S


def _single_speaker_stub(wav_path: str) -> list[dict]:
    duration = _get_audio_duration(wav_path)
    return [
        {
            "speaker_id": "SPEAKER_00",
            "start": 0.0,
            "end": round(duration, 3),
        }
    ]


# ── Phase 6 real implementation placeholder ───────────────────────────────────

async def _run_diarization(
    wav_path: str,
    num_speakers: int | None,
) -> list[dict]:
    """
    Full pyannote.audio diarization — Phase 6 implementation.
    Returns stub result until Phase 6 is wired in.
    """
    loop = asyncio.get_event_loop()
    result = await loop.run_in_executor(None, _sync_diarize, wav_path, num_speakers)
    return result


def _sync_diarize(wav_path: str, num_speakers: int | None) -> list[dict]:
    """
    Synchronous diarization. Attempts pyannote.audio; falls back to single-speaker stub.
    """
    try:
        from pyannote.audio import Pipeline  # type: ignore[import]
        import torch

        # Requires HUGGINGFACE_TOKEN env var and accepted pyannote model licence
        hf_token = os.environ.get("HUGGINGFACE_TOKEN")
        pipeline = Pipeline.from_pretrained(
            "pyannote/community-1",
            use_auth_token=hf_token,
        )

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        pipeline.to(device)

        diarize_kwargs: dict = {}
        if num_speakers is not None:
            diarize_kwargs["num_speakers"] = num_speakers

        diarization = pipeline(wav_path, **diarize_kwargs)

        segments: list[dict] = []
        for turn, _, speaker in diarization.itertracks(yield_label=True):
            segments.append({
                "speaker_id": speaker,
                "start": round(float(turn.start), 3),
                "end": round(float(turn.end), 3),
            })
        return segments if segments else _single_speaker_stub(wav_path)

    except ImportError:
        # pyannote.audio not installed — Phase 6 not yet active
        return _single_speaker_stub(wav_path)

    except Exception:
        # Auth failure, model download issue, etc. — degrade gracefully
        return _single_speaker_stub(wav_path)
