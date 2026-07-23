"""
Phase 5b tests — ASR engine stub mode, reconcile, diarize.
No GPU/models required: uses STUB_ASR=true.
"""
import os
import asyncio
import pathlib

import pytest

os.environ["STUB_ASR"] = "true"


def test_transcribe_stub_returns_correct_shape():
    from broll.speech.asr import transcribe
    result = asyncio.run(transcribe("fake_path.wav", language="hi"))
    assert "transcript" in result
    assert "words" in result
    assert "language" in result
    assert "model_id" in result
    assert isinstance(result["words"], list)


def test_transcribe_stub_words_have_timestamps():
    from broll.speech.asr import transcribe
    result = asyncio.run(transcribe("fake_path.wav"))
    if result["words"]:
        w = result["words"][0]
        assert "word" in w
        assert "start" in w
        assert "end" in w
        assert "confidence" in w


def test_transcribe_stub_has_duration():
    from broll.speech.asr import transcribe
    result = asyncio.run(transcribe("fake_path.wav", language="en"))
    assert "duration_s" in result
    assert isinstance(result["duration_s"], float)
    assert result["duration_s"] > 0


def test_transcribe_stub_model_id_uses_config_default():
    """Without explicit model_id, should use asr.selected from models.yaml."""
    from broll.speech.asr import transcribe
    result = asyncio.run(transcribe("fake_path.wav", language="hi"))
    # The default selected model in models.yaml is Qwen/Qwen3-ASR-1.7B
    assert result["model_id"] == "Qwen/Qwen3-ASR-1.7B"


def test_transcribe_stub_model_id_override():
    """Explicit model_id overrides models.yaml selection."""
    from broll.speech.asr import transcribe
    result = asyncio.run(
        transcribe("fake_path.wav", language="en", model_id="openai/whisper-large-v3")
    )
    assert result["model_id"] == "openai/whisper-large-v3"


def test_transcribe_stub_confidence_mean_in_range():
    from broll.speech.asr import transcribe
    result = asyncio.run(transcribe("fake_path.wav", language="hi"))
    cm = result["confidence_mean"]
    assert isinstance(cm, float)
    assert 0.0 <= cm <= 1.0


def test_align_stub_returns_words_unchanged():
    from broll.speech.align import align_words
    words = [{"word": "hello", "start": 0.0, "end": 0.5, "confidence": 0.9}]
    result = asyncio.run(align_words("fake.wav", "hello", "en", words))
    assert result == words


def test_align_stub_returns_empty_list_for_empty_words():
    from broll.speech.align import align_words
    result = asyncio.run(align_words("fake.wav", "", "en", []))
    assert result == []


def test_diarize_stub_returns_single_speaker():
    from broll.speech.diarize import diarize
    result = asyncio.run(diarize("fake.wav"))
    assert len(result) >= 1
    assert "speaker_id" in result[0]
    assert "start" in result[0]
    assert "end" in result[0]


def test_diarize_stub_speaker_id_format():
    from broll.speech.diarize import diarize
    result = asyncio.run(diarize("fake.wav"))
    assert result[0]["speaker_id"] == "SPEAKER_00"


def test_diarize_stub_start_is_zero():
    from broll.speech.diarize import diarize
    result = asyncio.run(diarize("fake.wav"))
    assert result[0]["start"] == 0.0


def test_diarize_stub_num_speakers_hint_ignored():
    """num_speakers hint accepted without error in stub mode."""
    from broll.speech.diarize import diarize
    result = asyncio.run(diarize("fake.wav", num_speakers=3))
    assert isinstance(result, list)
    assert len(result) >= 1


def test_reconcile_majority_vote_single_model():
    from broll.speech.reconcile import reconcile_transcripts
    hyps = [{"transcript": "hello world", "words": [], "model_id": "m1", "confidence_mean": 0.9}]
    result = reconcile_transcripts(hyps, strategy="majority_vote")
    assert result["transcript"] == "hello world"


def test_reconcile_highest_confidence_wins():
    from broll.speech.reconcile import reconcile_transcripts
    hyps = [
        {"transcript": "hello world", "words": [], "model_id": "m1", "confidence_mean": 0.7},
        {"transcript": "helo world", "words": [], "model_id": "m2", "confidence_mean": 0.9},
        {"transcript": "hello world", "words": [], "model_id": "m3", "confidence_mean": 0.6},
    ]
    result = reconcile_transcripts(hyps, strategy="highest_confidence")
    assert result["model_id"] == "m2"


def test_reconcile_primary_only_returns_first():
    from broll.speech.reconcile import reconcile_transcripts
    hyps = [
        {"transcript": "first hypothesis", "words": [], "model_id": "m1", "confidence_mean": 0.5},
        {"transcript": "second hypothesis", "words": [], "model_id": "m2", "confidence_mean": 0.95},
    ]
    result = reconcile_transcripts(hyps, strategy="primary_only")
    assert result["transcript"] == "first hypothesis"
    assert result["model_id"] == "m1"


def test_reconcile_majority_vote_three_models_agreement():
    """When 2/3 models agree on all tokens, the majority tokens are used."""
    from broll.speech.reconcile import reconcile_transcripts
    hyps = [
        {"transcript": "hello world", "words": [], "model_id": "m1", "confidence_mean": 0.8},
        {"transcript": "hello world", "words": [], "model_id": "m2", "confidence_mean": 0.75},
        {"transcript": "hello earth", "words": [], "model_id": "m3", "confidence_mean": 0.6},
    ]
    result = reconcile_transcripts(hyps, strategy="majority_vote")
    # "hello" agreed 3/3, "world" agreed 2/3 — majority wins
    assert result["transcript"] == "hello world"


def test_reconcile_strategy_key_in_output():
    from broll.speech.reconcile import reconcile_transcripts
    hyps = [{"transcript": "test", "words": [], "model_id": "m1", "confidence_mean": 0.8}]
    for strategy in ("majority_vote", "highest_confidence", "primary_only"):
        result = reconcile_transcripts(hyps, strategy=strategy)
        assert result.get("reconcile_strategy") == strategy


def test_reconcile_invalid_strategy_raises():
    from broll.speech.reconcile import reconcile_transcripts
    hyps = [{"transcript": "test", "words": [], "model_id": "m1", "confidence_mean": 0.8}]
    with pytest.raises(ValueError, match="Unknown reconcile strategy"):
        reconcile_transcripts(hyps, strategy="nonexistent")


def test_reconcile_empty_hypotheses_raises():
    from broll.speech.reconcile import reconcile_transcripts
    with pytest.raises(ValueError):
        reconcile_transcripts([], strategy="majority_vote")


def test_bakeoff_stub_mode(tmp_path):
    """Run bakeoff in stub mode, verify output file schema."""
    import json
    from broll.eval.asr_bakeoff import main as bakeoff_main

    output_file = tmp_path / "bakeoff_results.json"
    golden_dir = pathlib.Path("eval/golden/annotations/")

    # Call the function directly (avoids click 8.4.x + typer 0.12.x CLI incompatibility)
    bakeoff_main(
        golden_dir=golden_dir,
        output=output_file,
        stub=True,
    )

    data = json.loads(output_file.read_text(encoding="utf-8"))
    assert "winner" in data, "Missing 'winner' key"
    assert "results" in data, "Missing 'results' key"
    assert "bakeoff_date" in data, "Missing 'bakeoff_date' key"
    assert "n_clips" in data, "Missing 'n_clips' key"
    assert "rationale" in data, "Missing 'rationale' key"

    # Verify each model entry has required WER keys
    for model_id, model_data in data["results"].items():
        assert "wer_hi" in model_data, f"{model_id}: missing wer_hi"
        assert "wer_en" in model_data, f"{model_id}: missing wer_en"
        assert "wer_hinglish" in model_data, f"{model_id}: missing wer_hinglish"
        assert "latency_ms_batch1" in model_data, f"{model_id}: missing latency_ms_batch1"
        assert "vram_gb" in model_data, f"{model_id}: missing vram_gb"

    # Winner must be one of the bakeoff models
    assert data["winner"] in data["results"], "Winner not in results dict"


def test_bakeoff_stub_winner_is_qwen(tmp_path):
    """In stub mode, Qwen3-ASR-1.7B is expected to win per plan values."""
    import json
    from broll.eval.asr_bakeoff import main as bakeoff_main

    output_file = tmp_path / "bakeoff_results.json"
    bakeoff_main(
        golden_dir=pathlib.Path("eval/golden/annotations/"),
        output=output_file,
        stub=True,
    )
    data = json.loads(output_file.read_text(encoding="utf-8"))
    assert data["winner"] == "Qwen/Qwen3-ASR-1.7B"

