"""
Parameter sweep driver for Phase 4.

Original mode: grid sweep over fps × pruning_rate × max_frames × tokens_per_frame.
Full grid = 81 configs. In dry-run mode, just prints the grid.

Phase 4 mode (--phase 4): targeted sampling-param sweep over temperature/top_p configs,
runs VLM pipeline against all 30 golden clips, computes geometric mean of metrics,
selects winner, writes eval/golden/sweep_results.jsonl.

Set STUB_VLM=true to run in stub mode without a live vLLM endpoint.
"""

from __future__ import annotations

import itertools
import json
import logging
import math
import os
from pathlib import Path
from typing import Any, Dict, List

import typer

log = logging.getLogger(__name__)
app = typer.Typer(add_completion=False)

# ──────────────────────────────────────────────────────────────
# Original sweep grid (fps × pruning × max_frames × tokens)
# ──────────────────────────────────────────────────────────────

FPS_OPTIONS: List[float] = [1.0, 1.5, 2.0]
PRUNING_OPTIONS: List[float] = [0.0, 0.5, 0.75]
MAX_FRAMES_OPTIONS: List[int] = [8, 12, 16]
TOKENS_PER_FRAME_OPTIONS: List[int] = [150, 200, 300]

# ──────────────────────────────────────────────────────────────
# Phase 4 sampling-param configs (temperature × top_p)
# ──────────────────────────────────────────────────────────────

PHASE4_SAMPLING_CONFIGS: List[Dict[str, float]] = [
    {"temperature": 0.0, "top_p": 0.90},
    {"temperature": 0.0, "top_p": 0.95},
    {"temperature": 0.0, "top_p": 1.00},
    {"temperature": 0.1, "top_p": 0.90},
]

# Phase 4 gate thresholds — also imported by score.py
PHASE4_THRESHOLDS: Dict[str, Any] = {
    "chunk_type_accuracy": 0.80,
    "tier_accuracy": 0.75,
    "mean_temporal_iou": 0.90,
    "transcript_wer": 0.20,  # note: lower is better — gate checks wer <= threshold
}


# ──────────────────────────────────────────────────────────────
# Original grid helpers
# ──────────────────────────────────────────────────────────────

def build_grid() -> List[Dict[str, Any]]:
    configs = []
    for fps, pr, mf, tpf in itertools.product(
        FPS_OPTIONS, PRUNING_OPTIONS, MAX_FRAMES_OPTIONS, TOKENS_PER_FRAME_OPTIONS
    ):
        configs.append({
            "fps": fps,
            "pruning_rate": pr,
            "max_frames": mf,
            "tokens_per_frame": tpf,
        })
    return configs


def run_single_config(
    config: Dict[str, Any],
    golden_dir: Path,
) -> Dict[str, Any]:
    """
    Run a single sweep config against the golden set.
    Phase 4: replace stub with real VLM call + golden-set scoring.
    """
    return {
        **config,
        "chunk_type_accuracy": None,
        "tier_accuracy": None,
        "temporal_fidelity_pass": None,
        "gpu_hours_per_footage_hour": None,
        "cost_inr_per_footage_hour": None,
        "status": "not_run",
    }


# ──────────────────────────────────────────────────────────────
# Phase 4 sweep helpers
# ──────────────────────────────────────────────────────────────

def _load_golden_clips(golden_dir: Path) -> List[Dict[str, Any]]:
    """Load all annotation JSON files from the golden directory."""
    clips = []
    for f in sorted(golden_dir.glob("*.json")):
        with f.open(encoding="utf-8") as fh:
            clips.append(json.load(fh))
    return clips


def _stub_metrics_for_config(config: Dict[str, Any]) -> Dict[str, Any]:
    """
    Return synthetic metrics for stub mode.
    Varies slightly by config so winner selection is deterministic.
    temperature=0.0, top_p=0.95 is the synthetic winner.
    """
    base = {
        "chunk_type_accuracy": 0.85,
        "tier_accuracy": 0.80,
        "mean_temporal_iou": 0.93,
        "transcript_wer": 0.15,
    }
    # Slightly boost the second config (temp=0.0, top_p=0.95) to make it the winner
    if config.get("temperature") == 0.0 and config.get("top_p") == 0.95:
        base["chunk_type_accuracy"] = 0.88
        base["tier_accuracy"] = 0.83
        base["mean_temporal_iou"] = 0.95
        base["transcript_wer"] = 0.12
    return base


def _run_vlm_pipeline_for_config(
    config: Dict[str, Any],
    clips: List[Dict[str, Any]],
    stub: bool,
) -> Dict[str, Any]:
    """
    Run VLM pipeline over all golden clips with the given sampling config.
    In stub mode: returns synthetic metrics without calling VLM.
    In live mode: calls vLLM endpoint (VLLM_ENDPOINT env var).
    """
    if stub:
        return _stub_metrics_for_config(config)

    # Live mode — requires VLLM_ENDPOINT env var
    endpoint = os.environ.get("VLLM_ENDPOINT", "http://localhost:8100")
    log.info("Running live VLM pipeline against %s (clips=%d)", endpoint, len(clips))

    # Placeholder for real VLM pipeline call — implemented in Phase 4 production code
    # This would iterate over clips, call the VLM passes, compare against ground truth,
    # and aggregate metrics using eval/metrics.py functions.
    raise NotImplementedError(
        "Live VLM sweep requires full Phase 4 pipeline. "
        "Set STUB_VLM=true to run in stub mode."
    )


def _geometric_mean(metrics: Dict[str, Any]) -> float:
    """
    Compute geometric mean of the four Phase 4 metrics.
    transcript_wer is inverted (lower is better → higher score).
    Returns 0.0 if any metric is None or invalid.
    """
    chunk_acc = metrics.get("chunk_type_accuracy")
    tier_acc = metrics.get("tier_accuracy")
    mean_iou = metrics.get("mean_temporal_iou")
    wer = metrics.get("transcript_wer")

    if any(v is None for v in [chunk_acc, tier_acc, mean_iou, wer]):
        return 0.0

    # Invert WER: score = max(0, 1 - wer)
    wer_score = max(0.0, 1.0 - float(wer))

    try:
        product = float(chunk_acc) * float(tier_acc) * float(mean_iou) * wer_score
        if product <= 0.0:
            return 0.0
        return math.pow(product, 0.25)
    except (TypeError, ValueError):
        return 0.0


def run_phase4_sweep(
    golden_dir: Path,
    output_path: Path,
    stub: bool,
) -> Dict[str, Any]:
    """
    Execute the Phase 4 sampling-param sweep.
    Writes one JSONL line per config to output_path.
    Returns the winning config dict.
    """
    clips = _load_golden_clips(golden_dir)
    log.info("Loaded %d golden clips from %s", len(clips), golden_dir)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    results: List[Dict[str, Any]] = []

    with output_path.open("w", encoding="utf-8") as fh:
        for config in PHASE4_SAMPLING_CONFIGS:
            log.info("Running config: %s", config)
            metrics = _run_vlm_pipeline_for_config(config, clips, stub=stub)
            geomean = _geometric_mean(metrics)

            result = {
                "sampling_params": config,
                "n_clips": len(clips),
                "chunk_type_accuracy": metrics.get("chunk_type_accuracy"),
                "tier_accuracy": metrics.get("tier_accuracy"),
                "mean_temporal_iou": metrics.get("mean_temporal_iou"),
                "transcript_wer": metrics.get("transcript_wer"),
                "geometric_mean": geomean,
                "stub_mode": stub,
            }
            fh.write(json.dumps(result) + "\n")
            results.append(result)
            log.info(
                "Config %s → geomean=%.4f", config, geomean
            )

    # Select winner: highest geometric mean
    winner = max(results, key=lambda r: r["geometric_mean"])
    log.info("Winner: %s (geomean=%.4f)", winner["sampling_params"], winner["geometric_mean"])

    print(f"\nPhase 4 sweep complete. {len(results)} configs evaluated.")
    print(f"Results written to: {output_path}")
    print(f"Winner: {json.dumps(winner['sampling_params'])}")
    print(f"  chunk_type_accuracy : {winner['chunk_type_accuracy']:.4f}")
    print(f"  tier_accuracy       : {winner['tier_accuracy']:.4f}")
    print(f"  mean_temporal_iou   : {winner['mean_temporal_iou']:.4f}")
    print(f"  transcript_wer      : {winner['transcript_wer']:.4f}")
    print(f"  geometric_mean      : {winner['geometric_mean']:.4f}")

    return winner


# ──────────────────────────────────────────────────────────────
# CLI entrypoint
# ──────────────────────────────────────────────────────────────

@app.command()
def main(
    phase: int = typer.Option(0, "--phase", "-p", help="Sweep phase (0=original grid, 4=sampling params)"),
    golden_dir: Path = typer.Option(
        Path("eval/golden/annotations"), "--golden-dir"
    ),
    output: Path = typer.Option(
        Path("eval/sweep_results.json"), "--output"
    ),
    dry_run: bool = typer.Option(True, "--dry-run/--no-dry-run"),
    sku: str = typer.Option("H100_80GB", "--sku", help="GPU SKU for cost calculation"),
) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    stub = os.environ.get("STUB_VLM", "false").lower() in ("1", "true", "yes")

    if phase == 4:
        sweep_output = Path("eval/golden/sweep_results.jsonl")
        run_phase4_sweep(golden_dir, sweep_output, stub=stub)
        return

    # Original grid sweep (phase 0 / default)
    configs = build_grid()
    log.info("Sweep grid: %d configurations (sku=%s, dry_run=%s)", len(configs), sku, dry_run)

    if dry_run:
        log.info("Dry run — printing grid only. Pass --no-dry-run in Phase 4.")
        for cfg in configs[:5]:
            print(json.dumps(cfg))
        print(f"... {len(configs) - 5} more configs")
        output.write_text(
            json.dumps({"dry_run": True, "total_configs": len(configs), "sku": sku}, indent=2),
            encoding="utf-8",
        )
        return

    results = [run_single_config(cfg, golden_dir) for cfg in configs]
    output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    log.info("Results written to %s", output)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    app()
