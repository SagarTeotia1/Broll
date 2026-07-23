"""
Phase 11 — CMX 3600 EDL export.
"""

from __future__ import annotations

import math
from typing import List

from broll.memory.schemas import ChunkNode


def seconds_to_tc(seconds: float, frame_rate: int = 25) -> str:
    """Convert seconds to HH:MM:SS:FF timecode string."""
    total_frames = int(math.floor(seconds * frame_rate))
    ff = total_frames % frame_rate
    total_seconds = total_frames // frame_rate
    ss = total_seconds % 60
    total_minutes = total_seconds // 60
    mm = total_minutes % 60
    hh = total_minutes // 60
    return f"{hh:02d}:{mm:02d}:{ss:02d}:{ff:02d}"


def generate_edl(
    chunks: List[ChunkNode],
    title: str = "BRoll Export",
    frame_rate: int = 25,
) -> str:
    """
    Generate CMX 3600 EDL string from chunks.
    Only include qa_passed=True chunks, sorted by edit_priority.

    Format:
    TITLE: {title}
    FCM: NON-DROP FRAME

    001  AX       V     C        00:00:00:00 00:00:05:00 00:00:00:00 00:00:05:00
    * FROM CLIP NAME: {chunk_id}

    Timecode format: HH:MM:SS:FF at frame_rate fps.
    Use candidate_in/candidate_out if set, else tc_in/tc_out.
    """
    # Filter: qa_passed=True
    filtered = [c for c in chunks if c.qa_passed]

    # Sort by edit_priority (None → last)
    filtered.sort(key=lambda c: (c.edit_priority is None, c.edit_priority))

    lines: List[str] = [
        f"TITLE: {title}",
        "FCM: NON-DROP FRAME",
        "",
    ]

    record_tc = 0.0  # running record timecode position

    for idx, chunk in enumerate(filtered, start=1):
        tc_in = chunk.candidate_in if chunk.candidate_in is not None else chunk.tc_in
        tc_out = chunk.candidate_out if chunk.candidate_out is not None else chunk.tc_out
        duration = tc_out - tc_in

        src_in = seconds_to_tc(tc_in, frame_rate)
        src_out = seconds_to_tc(tc_out, frame_rate)
        rec_in = seconds_to_tc(record_tc, frame_rate)
        rec_out = seconds_to_tc(record_tc + duration, frame_rate)

        event_num = f"{idx:03d}"
        lines.append(
            f"{event_num}  AX       V     C        {src_in} {src_out} {rec_in} {rec_out}"
        )
        lines.append(f"* FROM CLIP NAME: {chunk.chunk_id}")
        lines.append("")

        record_tc += duration

    return "\n".join(lines)
