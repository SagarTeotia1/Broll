"""
Phase 6 audio pipeline tests.
All tests run with STUB_AUDIO=true — no GPU, no librosa, no silero-vad, no PANNs required.
"""

from __future__ import annotations

import os
import wave

# ── Set STUB_AUDIO before any broll imports ──────────────────────────────────
os.environ["STUB_AUDIO"] = "true"

import asyncio
import numpy as np

# ── Fixture WAV generator ────────────────────────────────────────────────────

FIXTURE_DIR = os.path.join(os.path.dirname(__file__), "fixtures")


def _write_wav(path: str, data_float32: np.ndarray, sample_rate: int = 16000) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    data_int16 = (data_float32 * 32767).astype(np.int16)
    with wave.open(path, "w") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(data_int16.tobytes())


def _ensure_fixtures() -> None:
    sr = 16000

    # speech_16k.wav — 5 seconds, sine wave + noise (fake "speech")
    speech_path = os.path.join(FIXTURE_DIR, "speech_16k.wav")
    if not os.path.exists(speech_path):
        t = np.linspace(0, 5.0, sr * 5, endpoint=False)
        data = 0.5 * np.sin(2 * np.pi * 440.0 * t) + 0.05 * np.random.randn(len(t))
        data = np.clip(data, -1.0, 1.0).astype(np.float32)
        _write_wav(speech_path, data, sr)

    # music_16k.wav — 5 seconds, rhythmic multi-frequency signal (fake "music")
    music_path = os.path.join(FIXTURE_DIR, "music_16k.wav")
    if not os.path.exists(music_path):
        t = np.linspace(0, 5.0, sr * 5, endpoint=False)
        # Add a rhythmic beat-like amplitude modulation at 2 Hz (120 BPM)
        beat_env = 0.5 * (1.0 + np.sin(2 * np.pi * 2.0 * t))
        data = beat_env * (
            0.3 * np.sin(2 * np.pi * 261.63 * t)  # C4
            + 0.2 * np.sin(2 * np.pi * 329.63 * t)  # E4
            + 0.1 * np.sin(2 * np.pi * 392.0 * t)   # G4
        )
        data = np.clip(data, -1.0, 1.0).astype(np.float32)
        _write_wav(music_path, data, sr)

    # silence_16k.wav — 2 seconds, near-silence (very low amplitude)
    silence_path = os.path.join(FIXTURE_DIR, "silence_16k.wav")
    if not os.path.exists(silence_path):
        data = (np.random.randn(sr * 2) * 0.0001).astype(np.float32)
        _write_wav(silence_path, data, sr)


# Generate fixtures at module load time (safe: pure numpy + wave stdlib)
_ensure_fixtures()

SPEECH_WAV = os.path.join(FIXTURE_DIR, "speech_16k.wav")
MUSIC_WAV = os.path.join(FIXTURE_DIR, "music_16k.wav")
SILENCE_WAV = os.path.join(FIXTURE_DIR, "silence_16k.wav")

# ── Helpers ──────────────────────────────────────────────────────────────────


def _run(coro):
    """Run a coroutine synchronously."""
    return asyncio.run(coro)


# ── Imports (after env var set) ──────────────────────────────────────────────

from broll.audio.vad import run_vad  # noqa: E402
from broll.audio.beats import run_beat_tracking  # noqa: E402
from broll.audio.events import classify_events  # noqa: E402
from broll.audio.loudness import measure_lufs  # noqa: E402
from broll.audio.roomtone import measure_room_tone  # noqa: E402
from broll.memory.schemas import AudioVAD, BeatGrid  # noqa: E402


# ── Tests ────────────────────────────────────────────────────────────────────

def test_vad_returns_audio_vad_shape():
    """VAD result is an AudioVAD with a segments list and a model_id string."""
    result = _run(run_vad("stub.wav"))
    assert isinstance(result, AudioVAD)
    assert isinstance(result.segments, list)
    assert isinstance(result.model_id, str)


def test_vad_stub_speech_fraction_in_range():
    """speech_fraction computed from stub VAD segments is in [0, 1]."""
    result = _run(run_vad("stub.wav"))
    if result.segments:
        total = result.segments[-1][1]
        speech = sum(e - s for s, e in result.segments)
        frac = speech / total if total > 0 else 0.0
    else:
        frac = 0.0
    assert 0.0 <= frac <= 1.0


def test_beats_returns_beat_grid_or_none():
    """Beat tracking returns a BeatGrid instance or None."""
    result = _run(run_beat_tracking("stub.wav"))
    assert result is None or isinstance(result, BeatGrid)


def test_beats_stub_bpm_positive():
    """If BeatGrid is returned in stub mode, bpm must be positive."""
    result = _run(run_beat_tracking("stub.wav"))
    if result is not None:
        assert result.bpm > 0


def test_events_returns_list():
    """classify_events always returns a list (empty in stub/no-ENABLE mode)."""
    result = _run(classify_events("stub.wav"))
    assert isinstance(result, list)


def test_loudness_returns_negative_float():
    """LUFS measurement returns a negative float."""
    result = _run(measure_lufs("stub.wav"))
    assert isinstance(result, float)
    assert result < 0


def test_roomtone_returns_negative_float():
    """Room tone measurement returns a negative float."""
    result = _run(measure_room_tone("stub.wav"))
    assert isinstance(result, float)
    assert result < 0


def test_audio_stage_populates_cursor_fields():
    """audio_stage fills all 5 expected cursor keys."""
    from broll.queue.worker import audio_stage

    stub_task = {
        "task_id": "test-audio-stage",
        "project_id": "proj-test",
        "client_id": "client-test",
        "proxy_uri": "gs://stub/stub_proxy.mp4",
        "wav_uri": "gs://stub/stub.wav",
        "phase_cursor": {"wav_path": "stub.wav"},
        "priority": 5,
    }

    cursor = _run(audio_stage(stub_task, pool=None))  # type: ignore[arg-type]

    assert "audio_lufs" in cursor
    assert "room_tone_db" in cursor
    assert "audio_vad" in cursor
    assert "beat_grid" in cursor
    assert "audio_events" in cursor

    assert isinstance(cursor["audio_lufs"], float)
    assert isinstance(cursor["room_tone_db"], float)
    assert isinstance(cursor["audio_vad"], dict)
    assert isinstance(cursor["audio_events"], list)
    # beat_grid can be None or a dict
    assert cursor["beat_grid"] is None or isinstance(cursor["beat_grid"], dict)


def test_vad_stub_with_fixture_wav():
    """Run VAD on the speech_16k.wav fixture — should return AudioVAD in stub mode."""
    result = _run(run_vad(SPEECH_WAV))
    assert isinstance(result, AudioVAD)
    assert isinstance(result.segments, list)


def test_lufs_stub_with_fixture_wav():
    """Run LUFS measurement on silence_16k.wav fixture — stub returns -18.0."""
    result = _run(measure_lufs(SILENCE_WAV))
    assert isinstance(result, float)
    assert result < 0
