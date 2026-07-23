"""
Phase 8 — Tests for word-boundary snapping in edit/timeline.py.
"""
from __future__ import annotations

from broll.edit.timeline import snap_in, snap_out, apply_word_snapping
from broll.memory.schemas import ChunkNode, ProvenanceBlock, WordAlignment


def _word(word: str, start: float, end: float, confidence: float = 1.0) -> WordAlignment:
    return WordAlignment(word=word, start=start, end=end, confidence=confidence)


def test_snap_in_to_nearest_word():
    """snap_in returns the start of the nearest word to tc within tolerance."""
    words = [
        _word("Hello", start=1.0, end=1.4),
        _word("world", start=2.0, end=2.5),
        _word("foo",   start=4.0, end=4.3),
    ]
    # tc=2.1, nearest word start is 2.0 ("world")
    result = snap_in(2.1, words, tolerance_s=0.5)
    assert result == 2.0


def test_snap_out_to_nearest_word():
    """snap_out returns the end of the nearest word to tc within tolerance."""
    words = [
        _word("Hello", start=1.0, end=1.4),
        _word("world", start=2.0, end=2.5),
        _word("foo",   start=4.0, end=4.3),
    ]
    # tc=2.4, nearest word end within tolerance (tc + 0.5 = 2.9) is 2.5 ("world")
    result = snap_out(2.4, words, tolerance_s=0.5)
    assert result == 2.5


def test_snap_fallback_on_no_words():
    """apply_word_snapping returns original (tc_in, tc_out) when words list is empty."""
    result = apply_word_snapping(3.0, 7.0, words=[], tolerance_s=0.5)
    assert result == (3.0, 7.0)


def test_snap_handles_long_pause():
    """snap_in returns tc unchanged when no word is within tolerance."""
    words = [
        _word("early", start=0.5, end=1.0),
    ]
    # tc=10.0, nearest word start=0.5 is far outside tolerance of 0.5
    # candidates: words where start >= 10.0 - 0.5 = 9.5 → none
    result = snap_in(10.0, words, tolerance_s=0.5)
    assert result == 10.0  # fallback to original tc


def test_candidate_stored_in_chunk_node():
    """ChunkNode.candidate_in and candidate_out can be set using snap results."""
    words = [
        _word("cut", start=3.0, end=3.5),
        _word("here", start=5.0, end=5.6),
    ]
    tc_in = 3.1
    tc_out = 5.5

    candidate_in, candidate_out = apply_word_snapping(tc_in, tc_out, words)

    chunk = ChunkNode(
        chunk_id="test_chunk_001",
        project_id="proj_01",
        client_id="client_01",
        task_id="task_01",
        tc_in=tc_in,
        tc_out=tc_out,
        candidate_in=candidate_in,
        candidate_out=candidate_out,
        provenance=ProvenanceBlock.stub("test"),
    )

    assert chunk.candidate_in == candidate_in
    assert chunk.candidate_out == candidate_out
    # Verify snap actually moved the values toward word boundaries
    assert chunk.candidate_in == 3.0   # snapped to start of "cut"
    assert chunk.candidate_out == 5.6  # snapped to end of "here"
