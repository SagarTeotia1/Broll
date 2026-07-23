"""
Metric functions for the BRoll golden-set eval harness.
All functions are pure — no IO, no side effects, no logging.
Imported by eval/score.py and tests.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple


# ──────────────────────────────────────────────────────────────
# Classification metrics
# ──────────────────────────────────────────────────────────────

def chunk_type_accuracy(
    predictions: List[str],
    ground_truths: List[str],
) -> float:
    """Exact match fraction for chunk_type classification."""
    if not predictions:
        return 0.0
    return sum(p == g for p, g in zip(predictions, ground_truths)) / len(predictions)


_TIER_ORDER: Dict[str, int] = {"PREMIUM": 3, "STANDARD": 2, "ARCHIVAL": 1, "REJECT": 0}


def tier_accuracy(
    predictions: List[str],
    ground_truths: List[str],
) -> float:
    """Exact match fraction for tier classification."""
    if not predictions:
        return 0.0
    return sum(p == g for p, g in zip(predictions, ground_truths)) / len(predictions)


def tier_mae(
    predictions: List[str],
    ground_truths: List[str],
) -> float:
    """Mean absolute error in tier ordinal distance (0 = best, 3 = worst)."""
    if not predictions:
        return 0.0
    diffs = [
        abs(_TIER_ORDER.get(p, 0) - _TIER_ORDER.get(g, 0))
        for p, g in zip(predictions, ground_truths)
    ]
    return sum(diffs) / len(diffs)


# ──────────────────────────────────────────────────────────────
# ASR metrics
# ──────────────────────────────────────────────────────────────

def transcript_wer(
    predictions: List[Optional[str]],
    ground_truths: List[Optional[str]],
) -> Optional[float]:
    """
    Word error rate using jiwer. Skips clips with null ground truth.
    Returns None if no valid pairs found (e.g. all clips are silent).
    """
    try:
        import jiwer
    except ImportError:
        return None

    pairs = [
        (p or "", g or "")
        for p, g in zip(predictions, ground_truths)
        if g is not None
    ]
    if not pairs:
        return None
    hyps = [p for p, _ in pairs]
    refs = [g for _, g in pairs]
    return float(jiwer.wer(refs, hyps))


# ──────────────────────────────────────────────────────────────
# Temporal metrics
# ──────────────────────────────────────────────────────────────

def temporal_iou(
    pred_in: float,
    pred_out: float,
    gt_in: float,
    gt_out: float,
) -> float:
    """Intersection over union of two time intervals. Returns 0.0 if no overlap."""
    intersection = max(0.0, min(pred_out, gt_out) - max(pred_in, gt_in))
    union = max(pred_out, gt_out) - min(pred_in, gt_in)
    return intersection / union if union > 0 else 0.0


def mean_temporal_iou(
    pred_pairs: List[Tuple[float, float]],
    gt_pairs: List[Tuple[float, float]],
) -> float:
    """Mean IoU across a list of interval pairs."""
    if not pred_pairs:
        return 0.0
    return sum(
        temporal_iou(pp[0], pp[1], gp[0], gp[1])
        for pp, gp in zip(pred_pairs, gt_pairs)
    ) / len(pred_pairs)


# ──────────────────────────────────────────────────────────────
# Face metrics
# ──────────────────────────────────────────────────────────────

def face_count_accuracy(
    pred_counts: List[int],
    gt_counts: List[int],
    tolerance: int = 0,
) -> float:
    """Fraction of clips where |pred - gt| <= tolerance."""
    if not pred_counts:
        return 0.0
    return sum(
        abs(p - g) <= tolerance for p, g in zip(pred_counts, gt_counts)
    ) / len(pred_counts)


# ──────────────────────────────────────────────────────────────
# Word-timestamp alignment
# ──────────────────────────────────────────────────────────────

def word_timestamp_drift_ms(
    pred_words: List[Dict[str, Any]],
    gt_words: List[Dict[str, Any]],
) -> Optional[float]:
    """
    Mean absolute error of word-start timestamps in milliseconds.
    Aligns by word text (case-insensitive). Returns None if no matching pairs found.
    Gate (§10): <= 80ms on code-switched spans specifically (not pooled).
    """
    gt_map: Dict[str, float] = {w["word"].lower(): w["start"] for w in gt_words}
    diffs: List[float] = []
    for pw in pred_words:
        gt_start = gt_map.get(pw["word"].lower())
        if gt_start is not None:
            diffs.append(abs(pw["start"] - gt_start) * 1000.0)
    return sum(diffs) / len(diffs) if diffs else None


# ──────────────────────────────────────────────────────────────
# Shot boundary
# ──────────────────────────────────────────────────────────────

def shot_boundary_f1(
    pred_boundaries: List[float],
    gt_boundaries: List[float],
    tolerance_s: float = 0.5,
) -> Dict[str, float]:
    """
    Compute F1, precision, recall for shot boundaries with a time tolerance.
    A predicted boundary matches a GT boundary if |pred - gt| <= tolerance_s.
    Returns dict with keys: f1, precision, recall.
    """
    matched_pred = set()
    matched_gt = set()
    for i, pred in enumerate(pred_boundaries):
        for j, gt in enumerate(gt_boundaries):
            if j not in matched_gt and abs(pred - gt) <= tolerance_s:
                matched_pred.add(i)
                matched_gt.add(j)
                break

    tp = len(matched_pred)
    fp = len(pred_boundaries) - tp
    fn = len(gt_boundaries) - len(matched_gt)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {"f1": f1, "precision": precision, "recall": recall}


# ──────────────────────────────────────────────────────────────
# Phase gate thresholds
# ──────────────────────────────────────────────────────────────

PHASE4_THRESHOLDS: Dict[str, Any] = {
    "chunk_type_accuracy": 0.80,
    "tier_accuracy": 0.75,
    "mean_temporal_iou": 0.90,
    "transcript_wer": 0.20,  # note: lower is better — gate checks wer <= threshold
}

PHASE_GATES: Dict[int, Dict[str, Any]] = {
    0: {
        "manifest_valid": True,
        "all_uris_reachable": True,
        "schema_validation_passed": True,
        "min_clips": 2,  # relaxed for initial dev — raise to 30 before Phase 1
    },
    1: {
        "store_roundtrip": True,
        "cursor_resume": True,
    },
    4: {
        "chunk_type_accuracy": 0.80,
        "tier_accuracy": 0.75,
        "mean_temporal_iou": 0.90,
        # transcript_wer is checked separately (<=) in check_phase_gate
        "transcript_wer_max": 0.20,
    },
    5: {
        "chunk_type_accuracy": 0.70,
        "tier_accuracy": 0.65,
    },
    7: {
        "mean_temporal_iou": 0.90,
        "montage_type_accuracy": 0.88,
        "shot_boundary_f1": 0.90,
    },
    9: {
        "retrieval_mrr_at_10": 0.70,
        "retrieval_recall_at_5": 0.75,
        "qdrant_collections_created": True,
    },
    6: {
        "vad_segment_iou_mean": 0.90,
        "beat_detection_accuracy": 0.85,
        "lufs_mae_db_max": 0.5,   # upper bound
        "room_tone_mae_db_max": 1.0,  # upper bound
    },
    11: {
        "cut_worthy_recall": 0.80,
        "cut_worthy_precision": 0.50,
        "in_out_frame_error_max": 6,
        "json_schema_validity": 1.0,
    },
}


def check_phase_gate(phase: int, results: Dict[str, Any]) -> bool:
    """
    Return True if all gate conditions for this phase are satisfied.
    Keys ending in '_max' are upper-bound checks (value must be <= threshold).
    All other numeric keys are lower-bound checks (value must be >= threshold).
    """
    gates = PHASE_GATES.get(phase, {})
    for key, threshold in gates.items():
        # Strip '_max' suffix to find the real results key
        results_key = key[:-4] if key.endswith("_max") else key
        val = results.get(results_key)
        if val is None:
            return False
        if isinstance(threshold, bool):
            if val is not threshold:
                return False
        elif isinstance(threshold, (int, float)):
            if key.endswith("_max"):
                # Upper-bound: value must be <= threshold
                if float(val) > float(threshold):
                    return False
            else:
                # Lower-bound: value must be >= threshold
                if val < threshold:
                    return False
    return True
