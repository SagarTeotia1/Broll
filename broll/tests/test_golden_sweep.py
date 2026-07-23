"""
Phase 4 gate tests — sweep runner validation.

Tests verify the sweep produces correct output structure, selects the right winner,
uses exactly 4 distinct configs, and that Phase 4 thresholds are correctly defined.

Run with: STUB_VLM=true pytest tests/test_golden_sweep.py -v
"""
from __future__ import annotations

import json
import os
from pathlib import Path


# Force stub mode for all tests in this module
os.environ.setdefault("STUB_VLM", "true")


# ──────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────

def _make_golden_dir(tmp_path: Path, n_clips: int = 3) -> Path:
    """Create a minimal golden annotations directory with stub clips."""
    annotations_dir = tmp_path / "golden" / "annotations"
    annotations_dir.mkdir(parents=True)

    for i in range(n_clips):
        clip = {
            "clip_id": f"clip_{i:03d}",
            "gcs_proxy_uri": f"gs://test-bucket/clip_{i:03d}.mp4",
            "gcs_wav_uri": f"gs://test-bucket/clip_{i:03d}.wav",
            "duration_seconds": 10.0 + i,
            "language": "hi-en",
            "ground_truth": {
                "chunk_type": "BROLL",
                "tier": "STANDARD",
                "tc_in": 0.0,
                "tc_out": 10.0 + i,
                "has_speech": False,
            },
            "footage_type": "wedding",
            "annotator": "test",
            "annotated_at": "2026-07-22T00:00:00Z",
            "annotation_version": "1.0",
        }
        (annotations_dir / f"clip_{i:03d}.json").write_text(
            json.dumps(clip), encoding="utf-8"
        )

    return annotations_dir


# ──────────────────────────────────────────────────────────────
# Tests
# ──────────────────────────────────────────────────────────────

def test_sweep_produces_jsonl(tmp_path: Path) -> None:
    """Run phase 4 sweep in stub mode; verify sweep_results.jsonl is created."""
    from broll.eval.sweep import run_phase4_sweep

    golden_dir = _make_golden_dir(tmp_path)
    output_path = tmp_path / "golden" / "sweep_results.jsonl"

    run_phase4_sweep(golden_dir=golden_dir, output_path=output_path, stub=True)

    assert output_path.exists(), "sweep_results.jsonl was not created"
    lines = [ln for ln in output_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) > 0, "sweep_results.jsonl is empty"


def test_sweep_selects_winner(tmp_path: Path) -> None:
    """Winner must be the config with the highest geometric mean."""
    from broll.eval.sweep import run_phase4_sweep

    golden_dir = _make_golden_dir(tmp_path)
    output_path = tmp_path / "golden" / "sweep_results.jsonl"

    winner = run_phase4_sweep(golden_dir=golden_dir, output_path=output_path, stub=True)

    # Load all results and verify winner is truly the best
    lines = [ln for ln in output_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    all_results = [json.loads(ln) for ln in lines]

    max_geomean = max(r["geometric_mean"] for r in all_results)
    assert winner["geometric_mean"] == max_geomean, (
        f"Winner geomean {winner['geometric_mean']} != max {max_geomean}"
    )


def test_phase4_thresholds_defined() -> None:
    """PHASE4_THRESHOLDS must exist in eval/sweep.py (or metrics.py) with correct values."""
    from broll.eval.sweep import PHASE4_THRESHOLDS
    from broll.eval.metrics import PHASE4_THRESHOLDS as METRICS_THRESHOLDS

    # Verify both exports exist and have the right keys
    for thresholds_dict in (PHASE4_THRESHOLDS, METRICS_THRESHOLDS):
        assert "chunk_type_accuracy" in thresholds_dict
        assert "tier_accuracy" in thresholds_dict
        assert "mean_temporal_iou" in thresholds_dict
        assert "transcript_wer" in thresholds_dict

        assert thresholds_dict["chunk_type_accuracy"] >= 0.80
        assert thresholds_dict["tier_accuracy"] >= 0.75
        assert thresholds_dict["mean_temporal_iou"] >= 0.90
        assert thresholds_dict["transcript_wer"] <= 0.20


def test_sweep_configs_correct() -> None:
    """Exactly 4 distinct configs are tested in Phase 4 sweep."""
    from broll.eval.sweep import PHASE4_SAMPLING_CONFIGS

    assert len(PHASE4_SAMPLING_CONFIGS) == 4, (
        f"Expected 4 sweep configs, got {len(PHASE4_SAMPLING_CONFIGS)}"
    )

    # All configs must be distinct
    serialised = [json.dumps(c, sort_keys=True) for c in PHASE4_SAMPLING_CONFIGS]
    assert len(set(serialised)) == 4, "Sweep configs must all be distinct"

    # Verify the exact required configs are present
    expected = [
        {"temperature": 0.0, "top_p": 0.90},
        {"temperature": 0.0, "top_p": 0.95},
        {"temperature": 0.0, "top_p": 1.00},
        {"temperature": 0.1, "top_p": 0.90},
    ]
    for exp in expected:
        assert exp in PHASE4_SAMPLING_CONFIGS, (
            f"Expected config {exp} not found in PHASE4_SAMPLING_CONFIGS"
        )


def test_sweep_result_schema(tmp_path: Path) -> None:
    """Each line in sweep_results.jsonl must have all required fields."""
    from broll.eval.sweep import run_phase4_sweep

    golden_dir = _make_golden_dir(tmp_path)
    output_path = tmp_path / "golden" / "sweep_results.jsonl"

    run_phase4_sweep(golden_dir=golden_dir, output_path=output_path, stub=True)

    required_fields = {
        "sampling_params",
        "n_clips",
        "chunk_type_accuracy",
        "tier_accuracy",
        "mean_temporal_iou",
        "transcript_wer",
        "geometric_mean",
        "stub_mode",
    }

    lines = [ln for ln in output_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 4, f"Expected 4 result lines (one per config), got {len(lines)}"

    for i, line in enumerate(lines):
        result = json.loads(line)
        missing = required_fields - result.keys()
        assert not missing, f"Line {i} missing fields: {missing}"

        # sampling_params must be a dict with temperature and top_p
        params = result["sampling_params"]
        assert isinstance(params, dict), f"Line {i}: sampling_params must be a dict"
        assert "temperature" in params, f"Line {i}: sampling_params missing 'temperature'"
        assert "top_p" in params, f"Line {i}: sampling_params missing 'top_p'"

        # geometric_mean must be a float
        assert isinstance(result["geometric_mean"], float), (
            f"Line {i}: geometric_mean must be float"
        )
        assert 0.0 <= result["geometric_mean"] <= 1.0, (
            f"Line {i}: geometric_mean {result['geometric_mean']} out of range [0,1]"
        )
