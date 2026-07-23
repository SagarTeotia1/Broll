"""
Phase 11 — QA pass: validates chunk completeness before export.
Pure function — no DB calls.
"""

from __future__ import annotations

from broll.memory.schemas import ChunkNode


def run_qa(chunk: ChunkNode) -> tuple[bool, list[str]]:
    """
    Run QA checks on a chunk. Returns (passed: bool, failures: list[str]).

    Checks:
    1. chunk.tier != "REJECT" → else fail "tier_rejected"
    2. chunk.chunk_type != "UNKNOWN" → else fail "chunk_type_unknown"
    3. chunk.tc_out > chunk.tc_in → else fail "invalid_timecodes"
    4. chunk.provenance is not None → else fail "missing_provenance"
    5. If chunk.vlm_analysis is not None:
       - vlm_analysis.action_summary != "" → else fail "empty_action_summary"

    passed = len(failures) == 0
    """
    failures: list[str] = []

    if chunk.tier == "REJECT":
        failures.append("tier_rejected")

    if chunk.chunk_type == "UNKNOWN":
        failures.append("chunk_type_unknown")

    if chunk.tc_out <= chunk.tc_in:
        failures.append("invalid_timecodes")

    if chunk.provenance is None:
        failures.append("missing_provenance")

    if chunk.vlm_analysis is not None:
        if chunk.vlm_analysis.action_summary == "":
            failures.append("empty_action_summary")

    passed = len(failures) == 0
    return (passed, failures)


def apply_qa(chunk: ChunkNode) -> ChunkNode:
    """
    Run QA and return new ChunkNode with qa_passed set.
    Pure function.
    """
    passed, _ = run_qa(chunk)
    return chunk.model_copy(update={"qa_passed": passed})
