"""
Phase 5b — ASR Engine.

Reads selected model from config/models.yaml (asr.selected) and transcribes WAV files.
Supports three backends:
  - Qwen/Qwen3-ASR-1.7B      → transformers AutoModelForSpeechSeq2Seq
  - ai4bharat/indicwhisper-v2 → faster-whisper
  - openai/whisper-large-v3   → faster-whisper

Set STUB_ASR=true to return synthetic data without loading any model (for offline/CI testing).
Model is cached as a module-level singleton — loaded once per process.
"""

from __future__ import annotations

import asyncio
import os
import pathlib
from typing import Any

import yaml

# ── Paths ────────────────────────────────────────────────────────────────────

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
_MODELS_YAML = _REPO_ROOT / "config" / "models.yaml"

# ── Stub flag ────────────────────────────────────────────────────────────────

_STUB_ASR: bool = os.environ.get("STUB_ASR", "").lower() in ("1", "true", "yes")

# ── Module-level singleton ────────────────────────────────────────────────────

_loaded_model_id: str | None = None
_loaded_model: Any = None          # backend-specific handle
_loaded_processor: Any = None      # transformers processor, or None for fw backends


# ── Config helpers ───────────────────────────────────────────────────────────

def _load_models_config() -> dict:
    with open(_MODELS_YAML, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def _get_selected_model_id() -> str:
    cfg = _load_models_config()
    return cfg["asr"]["selected"]


def _detect_backend(model_id: str) -> str:
    """Return 'transformers' or 'faster_whisper' based on model_id."""
    if "Qwen3-ASR" in model_id:
        return "transformers"
    # indicwhisper and openai/whisper both use faster-whisper
    return "faster_whisper"


# ── Stub helpers ─────────────────────────────────────────────────────────────

_STUB_SENTENCES: dict[str, list[str]] = {
    "hi": ["यह एक परीक्षण वाक्य है", "मुझे यह बहुत अच्छा लगा", "आज का दिन शानदार है"],
    "en": ["This is a test sentence", "The quick brown fox jumps over the lazy dog"],
    "hi-en": ["So the key thing to understand is", "matrix multiplication ka concept yahan se aata hai"],
    "ta": ["இந்த படிப்பு முறை மிகவும் உதவியாக இருந்தது"],
    "te": ["ఈ విద్యా విధానం చాలా ఉపయోగకరంగా ఉంది"],
}

_STUB_WORDS_PER_SECOND = 2.5  # approximate spoken word rate


def _make_stub_result(wav_path: str, language: str, model_id: str) -> dict:
    """
    Generate a plausible synthetic transcription result.
    Duration is estimated from filename hint or defaults to 10.0 s.
    """
    # Try to infer a duration from the path (e.g. for real golden clips, use a fixed default)
    duration_s = 10.0

    # Pick a sentence set for this language
    lang_key = language if language in _STUB_SENTENCES else "en"
    sentence = _STUB_SENTENCES[lang_key][hash(wav_path) % len(_STUB_SENTENCES[lang_key])]
    tokens = sentence.split()

    # Spread tokens evenly across the duration
    if tokens:
        gap = duration_s / len(tokens)
        words = []
        for i, tok in enumerate(tokens):
            w_start = round(i * gap, 3)
            w_end = round(w_start + gap * 0.85, 3)
            words.append({
                "word": tok,
                "start": w_start,
                "end": w_end,
                "confidence": round(0.82 + 0.1 * ((i % 3) / 3), 4),
            })
    else:
        words = []

    confidence_mean = (
        round(sum(w["confidence"] for w in words) / len(words), 4) if words else 0.0
    )

    return {
        "transcript": sentence,
        "words": words,
        "language": lang_key,
        "model_id": model_id,
        "confidence_mean": confidence_mean,
        "duration_s": duration_s,
    }


# ── Real model loading ────────────────────────────────────────────────────────

def _load_model_transformers(model_id: str) -> tuple[Any, Any]:
    """Load Qwen3-ASR via HuggingFace transformers. Returns (model, processor)."""
    try:
        import torch
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
    except ImportError as exc:
        raise ImportError(
            "transformers and torch are required for Qwen3-ASR backend. "
            "Install with: pip install torch transformers"
        ) from exc

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        model_id,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
        use_safetensors=True,
    )
    model.to(device)
    model.eval()
    return model, processor


def _load_model_faster_whisper(model_id: str) -> tuple[Any, None]:
    """Load openai/whisper or indicwhisper via faster-whisper. Returns (model, None)."""
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise ImportError(
            "faster-whisper is required for Whisper backends. "
            "Install with: pip install faster-whisper"
        ) from exc

    # faster-whisper uses the short model name or a local path
    # For HuggingFace hub IDs we strip the org prefix
    if "/" in model_id:
        short_name = model_id.split("/")[-1]
    else:
        short_name = model_id

    model = WhisperModel(short_name, device="auto", compute_type="float16")
    return model, None


def _ensure_model_loaded(model_id: str) -> None:
    global _loaded_model_id, _loaded_model, _loaded_processor

    if _loaded_model_id == model_id:
        return  # already cached

    backend = _detect_backend(model_id)
    if backend == "transformers":
        _loaded_model, _loaded_processor = _load_model_transformers(model_id)
    else:
        _loaded_model, _loaded_processor = _load_model_faster_whisper(model_id)

    _loaded_model_id = model_id


# ── Inference helpers ─────────────────────────────────────────────────────────

def _run_transformers(wav_path: str, language: str) -> dict:
    """Run Qwen3-ASR inference via transformers pipeline."""
    import torch
    import soundfile as sf

    audio_array, sample_rate = sf.read(wav_path, dtype="float32")
    if audio_array.ndim > 1:
        audio_array = audio_array.mean(axis=1)
    duration_s = float(len(audio_array)) / sample_rate

    inputs = _loaded_processor(
        audio_array,
        sampling_rate=sample_rate,
        return_tensors="pt",
    )
    device = next(_loaded_model.parameters()).device
    inputs = {k: v.to(device) for k, v in inputs.items()}

    generate_kwargs: dict[str, Any] = {"return_timestamps": True}
    if language != "auto":
        generate_kwargs["language"] = language

    with torch.no_grad():
        output = _loaded_model.generate(**inputs, **generate_kwargs)

    decoded = _loaded_processor.batch_decode(output, skip_special_tokens=True)
    transcript = decoded[0] if decoded else ""

    # Build word list from chunk timestamps when available
    words: list[dict] = []
    try:
        chunks = _loaded_processor.batch_decode(output, skip_special_tokens=False, output_offsets=True)
        for chunk in chunks[0].get("offsets", []):
            text = chunk.get("text", "").strip()
            ts = chunk.get("timestamp", (0.0, 0.0))
            if text:
                words.append({
                    "word": text,
                    "start": float(ts[0]) if ts[0] is not None else 0.0,
                    "end": float(ts[1]) if ts[1] is not None else 0.0,
                    "confidence": 0.9,
                })
    except Exception:
        # Fallback: no word-level timestamps
        words = []

    confidence_mean = (
        round(sum(w["confidence"] for w in words) / len(words), 4) if words else 0.85
    )
    detected_lang = language if language != "auto" else "hi"

    return {
        "transcript": transcript,
        "words": words,
        "language": detected_lang,
        "model_id": _loaded_model_id,
        "confidence_mean": confidence_mean,
        "duration_s": duration_s,
    }


def _run_faster_whisper(wav_path: str, language: str) -> dict:
    """Run faster-whisper inference."""
    import soundfile as sf

    # Get duration
    audio_array, sample_rate = sf.read(wav_path, dtype="float32")
    duration_s = float(len(audio_array)) / sample_rate

    transcribe_kwargs: dict[str, Any] = {"word_timestamps": True}
    if language != "auto":
        transcribe_kwargs["language"] = language

    segments, info = _loaded_model.transcribe(wav_path, **transcribe_kwargs)

    words: list[dict] = []
    transcript_parts: list[str] = []

    for segment in segments:
        transcript_parts.append(segment.text.strip())
        if hasattr(segment, "words") and segment.words:
            for w in segment.words:
                words.append({
                    "word": w.word.strip(),
                    "start": round(float(w.start), 3),
                    "end": round(float(w.end), 3),
                    "confidence": round(float(w.probability), 4),
                })

    transcript = " ".join(transcript_parts)
    detected_lang = info.language if language == "auto" else language
    confidence_mean = (
        round(sum(w["confidence"] for w in words) / len(words), 4) if words else 0.85
    )

    return {
        "transcript": transcript,
        "words": words,
        "language": detected_lang,
        "model_id": _loaded_model_id,
        "confidence_mean": confidence_mean,
        "duration_s": duration_s,
    }


# ── Public API ────────────────────────────────────────────────────────────────

async def transcribe(
    wav_path: str,
    language: str = "auto",
    model_id: str | None = None,
) -> dict:
    """
    Transcribe a WAV file and return a structured result dict.

    Returns:
        {
            "transcript": str,
            "words": list[{"word": str, "start": float, "end": float, "confidence": float}],
            "language": str,       # detected or provided
            "model_id": str,
            "confidence_mean": float,
            "duration_s": float,
        }

    In STUB_ASR mode (env STUB_ASR=true): returns synthetic data without loading any model.
    model_id overrides the asr.selected value in config/models.yaml when provided.
    """
    try:
        effective_model_id = model_id or _get_selected_model_id()
    except Exception:
        effective_model_id = model_id or "stub_asr"

    if _STUB_ASR:
        await asyncio.sleep(0)
        return _make_stub_result(wav_path, language if language != "auto" else "en", effective_model_id)

    # Real inference — run blocking work in thread pool to keep the event loop free
    loop = asyncio.get_event_loop()
    result = await loop.run_in_executor(
        None, _run_sync_transcribe, wav_path, language, effective_model_id
    )
    return result


def _run_sync_transcribe(wav_path: str, language: str, model_id: str) -> dict:
    """Synchronous transcription called from the executor thread."""
    _ensure_model_loaded(model_id)
    backend = _detect_backend(model_id)
    if backend == "transformers":
        return _run_transformers(wav_path, language)
    return _run_faster_whisper(wav_path, language)
