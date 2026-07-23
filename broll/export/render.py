"""
Phase 11 — Render stub. On GPU VM: ffmpeg concat filter.
"""

from __future__ import annotations

from typing import Dict, Any, List

from broll.memory.schemas import ChunkNode


def render_timeline(
    chunks: List[ChunkNode],
    output_path: str,
    frame_rate: int = 25,
    stub: bool = True,
) -> Dict[str, Any]:
    """
    Render chunks to output_path using ffmpeg concat.
    In stub mode (stub=True or no proxy URIs): returns synthetic result dict
    without running ffmpeg. stub=True always on dev; set to False on GPU VM
    with real proxy URIs.

    Returns:
    {
        "output_path": output_path,
        "n_chunks": len(chunks),
        "duration_s": sum of chunk durations,
        "stub": stub,
    }
    """
    # Filter: qa_passed=True and tier != "REJECT"
    filtered = [c for c in chunks if c.qa_passed and c.tier != "REJECT"]

    duration_s = sum(
        (c.candidate_out if c.candidate_out is not None else c.tc_out)
        - (c.candidate_in if c.candidate_in is not None else c.tc_in)
        for c in filtered
    )

    if stub:
        return {
            "output_path": output_path,
            "n_chunks": len(filtered),
            "duration_s": duration_s,
            "stub": True,
        }

    # Live mode — build ffmpeg concat and run
    try:
        import subprocess
        import tempfile
        import os

        # Build concat list file
        concat_lines: List[str] = []
        for chunk in filtered:
            proxy_uri = getattr(chunk, "proxy_uri", None)
            if not proxy_uri:
                # Fall back to stub if no proxy URIs available
                return {
                    "output_path": output_path,
                    "n_chunks": len(filtered),
                    "duration_s": duration_s,
                    "stub": True,
                }
            tc_in = chunk.candidate_in if chunk.candidate_in is not None else chunk.tc_in
            tc_out = chunk.candidate_out if chunk.candidate_out is not None else chunk.tc_out
            concat_lines.append(f"file '{proxy_uri}'")
            concat_lines.append(f"inpoint {tc_in}")
            concat_lines.append(f"outpoint {tc_out}")

        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".txt", delete=False, encoding="utf-8"
        ) as tmp:
            tmp.write("\n".join(concat_lines))
            concat_file = tmp.name

        try:
            subprocess.run(
                [
                    "ffmpeg", "-y",
                    "-f", "concat",
                    "-safe", "0",
                    "-i", concat_file,
                    "-c", "copy",
                    "-r", str(frame_rate),
                    output_path,
                ],
                check=True,
                capture_output=True,
            )
        finally:
            os.unlink(concat_file)

        return {
            "output_path": output_path,
            "n_chunks": len(filtered),
            "duration_s": duration_s,
            "stub": False,
        }

    except Exception:
        # Any failure falls back to stub result
        return {
            "output_path": output_path,
            "n_chunks": len(filtered),
            "duration_s": duration_s,
            "stub": True,
        }
