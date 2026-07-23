"""
Tests for Phase 11 edit brain and QA pass.
Pure-function tests — no DB, no network.
"""

from __future__ import annotations

from broll.memory.schemas import (
    CandidateInOut,
    ChunkNode,
    ProvenanceBlock,
    VLMAnalysis,
)
from broll.edit.brain import (
    assign_edit_priority,
    run_brain,
    score_cut_worthiness,
    select_candidate_in_out,
)
from broll.edit.qa import apply_qa, run_qa


# ── Helpers ────────────────────────────────────────────────────────────────────

def _make_chunk(**kwargs) -> ChunkNode:
    """Return a minimal valid ChunkNode with sensible defaults."""
    defaults = dict(
        chunk_id="test_chunk",
        project_id="proj",
        client_id="client",
        tc_in=0.0,
        tc_out=5.0,
        chunk_type="BROLL",
        tier="STANDARD",
        provenance=ProvenanceBlock.stub("test"),
    )
    defaults.update(kwargs)
    return ChunkNode(**defaults)


def _make_vlm(**kwargs) -> VLMAnalysis:
    defaults = dict(
        cut_worthy=False,
        b_roll_suitable=False,
        visual_quality_flags=[],
        action_summary="some action",
        candidate_in_out=[],
    )
    defaults.update(kwargs)
    return VLMAnalysis(**defaults)


# ── score_cut_worthiness ───────────────────────────────────────────────────────

def test_score_cut_worthy_vlm_true():
    """chunk with cut_worthy=True scores >= 0.4"""
    chunk = _make_chunk(vlm_analysis=_make_vlm(cut_worthy=True))
    score = score_cut_worthiness(chunk)
    assert score >= 0.4


def test_score_cut_worthy_vlm_false():
    """chunk with no vlm_analysis scores < 0.4"""
    chunk = _make_chunk(vlm_analysis=None, tier="ARCHIVAL")
    score = score_cut_worthiness(chunk)
    assert score < 0.4


def test_score_clamped_to_one():
    """max possible score <= 1.0"""
    chunk = _make_chunk(
        vlm_analysis=_make_vlm(
            cut_worthy=True,
            b_roll_suitable=True,
            visual_quality_flags=[],
        ),
        tier="PREMIUM",
        audio_lufs=-10.0,  # > -23.0
    )
    score = score_cut_worthiness(chunk)
    assert score <= 1.0


# ── assign_edit_priority ───────────────────────────────────────────────────────

def test_assign_priority_high_score():
    """score >= 0.8 → priority 1"""
    # cut_worthy(+0.4) + b_roll_suitable(+0.2) + PREMIUM(+0.2) + loud audio(+0.1) + no flags(+0.1) = 1.0
    chunk = _make_chunk(
        vlm_analysis=_make_vlm(
            cut_worthy=True,
            b_roll_suitable=True,
            visual_quality_flags=[],
        ),
        tier="PREMIUM",
        audio_lufs=-10.0,
    )
    priority = assign_edit_priority(chunk)
    assert priority == 1


def test_assign_priority_low_score():
    """score < 0.2 → priority 5"""
    # no vlm_analysis, tier=ARCHIVAL (0 bonus), no audio_lufs → score == 0.0
    chunk = _make_chunk(vlm_analysis=None, tier="ARCHIVAL", audio_lufs=None)
    priority = assign_edit_priority(chunk)
    assert priority == 5


# ── select_candidate_in_out ────────────────────────────────────────────────────

def test_select_candidate_fallback_to_tc():
    """no candidate_in_out → returns (tc_in, tc_out)"""
    chunk = _make_chunk(tc_in=1.0, tc_out=4.0, vlm_analysis=_make_vlm(candidate_in_out=[]))
    in_ts, out_ts = select_candidate_in_out(chunk)
    assert in_ts == 1.0
    assert out_ts == 4.0


def test_select_candidate_picks_highest_quality():
    """multiple candidates → highest quality wins"""
    low = CandidateInOut(in_ts=0.0, out_ts=2.0, in_frame=0, out_frame=48, quality=0.3)
    high = CandidateInOut(in_ts=1.0, out_ts=3.5, in_frame=24, out_frame=84, quality=0.9)
    chunk = _make_chunk(vlm_analysis=_make_vlm(candidate_in_out=[low, high]))
    in_ts, out_ts = select_candidate_in_out(chunk)
    assert in_ts == 1.0
    assert out_ts == 3.5


# ── run_brain ─────────────────────────────────────────────────────────────────

def test_run_brain_sets_priority():
    """run_brain returns chunk with edit_priority set"""
    chunk = _make_chunk()
    result = run_brain(chunk)
    assert result.edit_priority is not None
    assert 1 <= result.edit_priority <= 5


def test_run_brain_sets_candidate():
    """run_brain returns chunk with candidate_in/out set"""
    chunk = _make_chunk(tc_in=2.0, tc_out=7.0)
    result = run_brain(chunk)
    assert result.candidate_in is not None
    assert result.candidate_out is not None


def test_run_brain_does_not_mutate_input():
    """run_brain is a pure function — original chunk unchanged"""
    chunk = _make_chunk()
    assert chunk.edit_priority is None
    _ = run_brain(chunk)
    assert chunk.edit_priority is None


# ── run_qa / apply_qa ─────────────────────────────────────────────────────────

def test_qa_passes_valid_chunk():
    """valid chunk → qa_passed=True"""
    chunk = _make_chunk(
        chunk_type="BROLL",
        tier="STANDARD",
        tc_in=0.0,
        tc_out=5.0,
        vlm_analysis=_make_vlm(action_summary="walking down the street"),
    )
    result = apply_qa(chunk)
    assert result.qa_passed is True


def test_qa_fails_rejected_tier():
    """tier=REJECT → qa_passed=False, 'tier_rejected' in failures"""
    chunk = _make_chunk(tier="REJECT")
    passed, failures = run_qa(chunk)
    assert passed is False
    assert "tier_rejected" in failures
