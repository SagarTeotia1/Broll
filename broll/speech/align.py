"""
Phase 5b — Word-level forced alignment.

Refines word timestamps produced by asr.transcribe() using forced alignment.
Backend: whisperx (preferred) or ctc_forced_aligner.

In STUB_ASR mode (env STUB_ASR=true): returns the input words unchanged.
"""

from __future__ import annotations

import asyncio
import os

_STUB_ASR: bool = os.environ.get("STUB_ASR", "").lower() in ("1", "true", "yes")


async def align_words(
    wav_path: str,
    transcript: str,
    language: str,
    words: list[dict],
) -> list[dict]:
    """
    Refine word timestamps via forced alignment.

    Args:
        wav_path:   Path to WAV file.
        transcript: Full transcript string (from asr.transcribe).
        language:   Language code, e.g. "hi", "en", "ta".
        words:      Word list from asr.transcribe() —
                    each dict has keys: word, start, end, confidence.

    Returns:
        List of {word, start, end, confidence} with improved timing.
        In STUB_ASR mode: returns the input words list unchanged.
    """
    await asyncio.sleep(0)  # keep async contract

    if _STUB_ASR:
        return words

    return await _run_alignment(wav_path, transcript, language, words)


async def _run_alignment(
    wav_path: str,
    transcript: str,
    language: str,
    words: list[dict],
) -> list[dict]:
    """Run real forced alignment using whisperx or ctc_forced_aligner."""
    loop = asyncio.get_event_loop()
    result = await loop.run_in_executor(
        None, _sync_align, wav_path, transcript, language, words
    )
    return result


def _sync_align(
    wav_path: str,
    transcript: str,
    language: str,
    words: list[dict],
) -> list[dict]:
    """
    Synchronous alignment — tries whisperx first, falls back to ctc_forced_aligner,
    and finally returns the original words if neither is available.
    """
    # ── Try whisperx ─────────────────────────────────────────────────────────
    try:
        import whisperx  # type: ignore[import]
        import torch

        audio = whisperx.load_audio(wav_path)
        align_model, metadata = whisperx.load_align_model(
            language_code=language,
            device="cuda" if torch.cuda.is_available() else "cpu",
        )

        # whisperx expects segments format: [{"text": ..., "words": [...]}]
        segments = [{"text": transcript, "words": words}]
        result = whisperx.align(
            segments,
            align_model,
            metadata,
            audio,
            device="cuda" if torch.cuda.is_available() else "cpu",
        )
        aligned_words: list[dict] = []
        for seg in result.get("segments", []):
            for w in seg.get("words", []):
                aligned_words.append({
                    "word": w.get("word", "").strip(),
                    "start": round(float(w.get("start", 0.0)), 3),
                    "end": round(float(w.get("end", 0.0)), 3),
                    "confidence": round(float(w.get("score", 0.9)), 4),
                })
        return aligned_words if aligned_words else words

    except ImportError:
        pass  # whisperx not installed — try next backend

    except Exception:
        # Alignment failed at runtime — fall through
        pass

    # ── Try ctc_forced_aligner ────────────────────────────────────────────────
    try:
        from ctc_forced_aligner import (  # type: ignore[import]
            load_alignment_model,
            generate_emissions,
            get_alignments,
            get_spans,
            postprocess_results,
        )
        import torchaudio
        import torch

        device = "cuda" if torch.cuda.is_available() else "cpu"
        alignment_model, alignment_tokenizer = load_alignment_model(device)

        waveform, sr = torchaudio.load(wav_path)
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)

        emissions, stride = generate_emissions(
            alignment_model, waveform.to(device), batch_size=8
        )
        tokens_starred, text_starred = alignment_tokenizer(
            [transcript], language=language, split_size="word"
        )
        segments_list, scores = get_alignments(
            emissions,
            tokens_starred,
            alignment_tokenizer,
        )
        spans = get_spans(tokens_starred, segments_list)
        result_words = postprocess_results(text_starred, spans, stride, scores)

        aligned: list[dict] = []
        for item in result_words[0]:
            aligned.append({
                "word": item["text"],
                "start": round(float(item["start"]), 3),
                "end": round(float(item["end"]), 3),
                "confidence": round(float(item.get("score", 0.9)), 4),
            })
        return aligned if aligned else words

    except ImportError:
        pass

    except Exception:
        pass

    # ── Final fallback: return input words unmodified ─────────────────────────
    return words
