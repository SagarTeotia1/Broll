"""
Phase 8 — Word-boundary snapping for candidate_in / candidate_out.
"""
from __future__ import annotations
from broll.memory.schemas import WordAlignment
from typing import List

def snap_in(tc: float, words: List[WordAlignment], tolerance_s: float = 0.5) -> float:
    """
    Find the start of the first word that begins after tc - tolerance_s.
    If no word found within tolerance, return tc unchanged.
    """
    candidates = [w for w in words if w.start >= tc - tolerance_s]
    if not candidates:
        return tc
    nearest = min(candidates, key=lambda w: abs(w.start - tc))
    return nearest.start

def snap_out(tc: float, words: List[WordAlignment], tolerance_s: float = 0.5) -> float:
    """
    Find the end of the last word that ends before tc + tolerance_s.
    """
    candidates = [w for w in words if w.end <= tc + tolerance_s]
    if not candidates:
        return tc
    nearest = min(candidates, key=lambda w: abs(w.end - tc))
    return nearest.end

def apply_word_snapping(
    tc_in: float,
    tc_out: float,
    words: List[WordAlignment],
    tolerance_s: float = 0.5,
) -> tuple[float, float]:
    """
    Snap tc_in and tc_out to nearest word boundaries.
    Returns (candidate_in, candidate_out).
    Falls back to (tc_in, tc_out) if words is empty.
    """
    if not words:
        return tc_in, tc_out
    return snap_in(tc_in, words, tolerance_s), snap_out(tc_out, words, tolerance_s)
