"""
Phase 11 — Edit brain: scores cut-worthiness and assigns edit priority.
Pure functions — no DB calls, no side effects.
"""

from __future__ import annotations

from broll.memory.schemas import ChunkNode, CandidateInOut


def score_cut_worthiness(chunk: ChunkNode) -> float:
    """
    Composite score [0.0, 1.0] based on:
    - vlm_analysis.cut_worthy: +0.4 if True
    - vlm_analysis.b_roll_suitable: +0.2 if True
    - tier == "PREMIUM": +0.2
    - tier == "STANDARD": +0.1
    - audio_lufs is not None and audio_lufs > -23.0: +0.1
    - visual_quality_flags empty: +0.1 (no quality issues)
    Returns clamped float [0.0, 1.0].
    """
    score = 0.0

    if chunk.vlm_analysis is not None:
        if chunk.vlm_analysis.cut_worthy:
            score += 0.4
        if chunk.vlm_analysis.b_roll_suitable:
            score += 0.2
        if not chunk.vlm_analysis.visual_quality_flags:
            score += 0.1
    else:
        # No VLM analysis — no quality flags to penalise, but award nothing
        pass

    if chunk.tier == "PREMIUM":
        score += 0.2
    elif chunk.tier == "STANDARD":
        score += 0.1

    if chunk.audio_lufs is not None and chunk.audio_lufs > -23.0:
        score += 0.1

    return max(0.0, min(1.0, score))


def assign_edit_priority(chunk: ChunkNode) -> int:
    """
    Returns priority 1–10 (1=highest).
    Based on score_cut_worthiness:
    - score >= 0.8: priority 1
    - score >= 0.6: priority 2
    - score >= 0.4: priority 3
    - score >= 0.2: priority 4
    - else: priority 5
    """
    score = score_cut_worthiness(chunk)
    if score >= 0.8:
        return 1
    if score >= 0.6:
        return 2
    if score >= 0.4:
        return 3
    if score >= 0.2:
        return 4
    return 5


def select_candidate_in_out(chunk: ChunkNode) -> tuple[float, float]:
    """
    Select best candidate_in/candidate_out from vlm_analysis.candidate_in_out.
    If multiple CandidateInOut entries, pick highest quality.
    If none, fall back to (chunk.tc_in, chunk.tc_out).
    Returns (in_ts, out_ts).
    """
    candidates: list[CandidateInOut] = []
    if chunk.vlm_analysis is not None:
        candidates = chunk.vlm_analysis.candidate_in_out

    if not candidates:
        return (chunk.tc_in, chunk.tc_out)

    best = max(candidates, key=lambda c: c.quality)
    return (best.in_ts, best.out_ts)


def run_brain(chunk: ChunkNode) -> ChunkNode:
    """
    Run full brain pass on a chunk. Returns updated ChunkNode with:
    - edit_priority set
    - candidate_in / candidate_out set (from select_candidate_in_out)
    Pure function — returns new ChunkNode, doesn't mutate input.
    """
    priority = assign_edit_priority(chunk)
    candidate_in, candidate_out = select_candidate_in_out(chunk)

    return chunk.model_copy(update={
        "edit_priority": priority,
        "candidate_in": candidate_in,
        "candidate_out": candidate_out,
    })
