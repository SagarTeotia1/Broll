"""
Phase 11 — Export layer tests.
Tests for broll/export/fcpxml.py, broll/export/edl.py, broll/export/render.py.
"""

from __future__ import annotations


from broll.memory.schemas import ChunkNode, ProvenanceBlock
from broll.export.fcpxml import generate_fcpxml, validate_fcpxml
from broll.export.edl import generate_edl, seconds_to_tc
from broll.export.render import render_timeline


# ──────────────────────────────────────────────────────────────
# Helper
# ──────────────────────────────────────────────────────────────

def _chunk(
    chunk_id: str = "c001",
    tier: str = "STANDARD",
    qa_passed: bool = True,
    priority: int = 1,
) -> ChunkNode:
    return ChunkNode(
        chunk_id=chunk_id,
        project_id="p1",
        client_id="c1",
        tc_in=0.0,
        tc_out=5.0,
        tier=tier,
        qa_passed=qa_passed,
        edit_priority=priority,
        provenance=ProvenanceBlock.stub("test"),
    )


# ──────────────────────────────────────────────────────────────
# FCPXML tests
# ──────────────────────────────────────────────────────────────

def test_generate_fcpxml_returns_string():
    """generate_fcpxml returns a str."""
    chunks = [_chunk()]
    result = generate_fcpxml(chunks)
    assert isinstance(result, str)


def test_generate_fcpxml_is_valid_xml():
    """validate_fcpxml returns True on generate_fcpxml output."""
    chunks = [_chunk()]
    xml_str = generate_fcpxml(chunks)
    assert validate_fcpxml(xml_str) is True


def test_generate_fcpxml_contains_chunk_id():
    """chunk_id appears in the generated FCPXML output."""
    chunks = [_chunk(chunk_id="abc123xyz")]
    xml_str = generate_fcpxml(chunks)
    assert "abc123xyz" in xml_str


def test_generate_fcpxml_skips_rejected_chunks():
    """Chunks with tier=REJECT are not included in the FCPXML output."""
    chunks = [
        _chunk(chunk_id="keep001", tier="STANDARD"),
        _chunk(chunk_id="reject001", tier="REJECT"),
    ]
    xml_str = generate_fcpxml(chunks)
    assert "keep001" in xml_str
    assert "reject001" not in xml_str


# ──────────────────────────────────────────────────────────────
# EDL tests
# ──────────────────────────────────────────────────────────────

def test_generate_edl_returns_string():
    """generate_edl returns a str."""
    chunks = [_chunk()]
    result = generate_edl(chunks)
    assert isinstance(result, str)


def test_generate_edl_contains_title():
    """The title appears in the generated EDL output."""
    chunks = [_chunk()]
    title = "My Test Export"
    result = generate_edl(chunks, title=title)
    assert title in result


def test_seconds_to_tc_zero():
    """seconds_to_tc(0.0) returns '00:00:00:00'."""
    assert seconds_to_tc(0.0) == "00:00:00:00"


# ──────────────────────────────────────────────────────────────
# Render tests
# ──────────────────────────────────────────────────────────────

def test_render_timeline_stub_returns_dict():
    """render_timeline in stub mode returns a dict with n_chunks key."""
    chunks = [_chunk(chunk_id="r001"), _chunk(chunk_id="r002", priority=2)]
    result = render_timeline(chunks, output_path="/tmp/out.mp4", stub=True)
    assert isinstance(result, dict)
    assert "n_chunks" in result
    assert result["n_chunks"] == 2
