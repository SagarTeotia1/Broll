"""
Phase 2 gate — verify parallel VLM passes run concurrently.

Tests:
- In stub mode, batch_infer completes in << N × single_pass_time
- All 4 parallel passes return results (no missing keys)
- Emotion pass (sequential) returns result with correct shape
- Speedup log structure is correct
- Worker.vlm_stage populates all vlm_* fields in cursor
- No pass module imports httpx directly (architecture invariant)
"""

from __future__ import annotations

import ast
import asyncio
import os
import time
from pathlib import Path
from typing import Any, Dict

import pytest

# Force stub mode for all tests in this module
os.environ["STUB_VLM"] = "true"


# ── Fixtures ───────────────────────────────────────────────────────────────────

@pytest.fixture
def stub_task() -> Dict[str, Any]:
    return {
        "task_id": "3fa85f64-5717-4562-b3fc-2c963f66afa6",
        "project_id": "test-project",
        "client_id": "test-client",
        "proxy_uri": "gs://stub/test_proxy.mp4",
        "wav_uri": "gs://stub/test.wav",
        "phase_cursor": {},
        "priority": 5,
    }


# ── batch_infer timing ─────────────────────────────────────────────────────────

def test_batch_infer_stub_under_500ms():
    """
    In stub mode, 4 concurrent passes complete in < 500ms (includes cold-start imports).
    On the VM (Linux, warm process), expect < 50ms. 500ms threshold covers Windows CI cold-start.
    """
    from broll.vlm.client import batch_infer
    from broll.memory.schemas import ChunkNode, ProvenanceBlock
    from broll.vlm.passes import scene_pass, action_pass, motion_pass, technical_pass

    stub_chunk = ChunkNode(
        chunk_id="test123",
        project_id="p1",
        client_id="c1",
        tc_in=0.0,
        tc_out=10.0,
        provenance=ProvenanceBlock.stub("test"),
    )
    keyframe_uris = ["gs://stub/frame_0001.jpg", "gs://stub/frame_0002.jpg"]

    requests = [
        scene_pass.build_request(keyframe_uris, stub_chunk),
        action_pass.build_request(keyframe_uris, stub_chunk),
        motion_pass.build_request(keyframe_uris, stub_chunk),
        technical_pass.build_request(keyframe_uris, stub_chunk),
    ]

    async def _run():
        return await batch_infer(requests, measure_speedup=False)

    t0 = time.perf_counter()
    results, _ = asyncio.run(_run())
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert elapsed_ms < 500.0, f"Stub batch_infer took {elapsed_ms:.1f}ms — too slow"
    assert len(results) == 4


def test_batch_infer_returns_speedup_log():
    """measure_speedup=True produces a correctly structured log."""
    from broll.vlm.client import batch_infer
    from broll.memory.schemas import ChunkNode, ProvenanceBlock
    from broll.vlm.passes import scene_pass

    stub_chunk = ChunkNode(
        chunk_id="test123", project_id="p1", client_id="c1",
        tc_in=0.0, tc_out=10.0, provenance=ProvenanceBlock.stub("test"),
    )
    requests = [scene_pass.build_request(["gs://stub/f.jpg"], stub_chunk)]

    results, speedup_log = asyncio.run(
        batch_infer(requests, measure_speedup=True)
    )

    assert speedup_log is not None
    assert "actual_parallel_ms" in speedup_log
    assert "speedup_factor" in speedup_log
    assert "passed" in speedup_log


# ── Pass output shapes ─────────────────────────────────────────────────────────

def test_scene_pass_result_has_required_keys():
    from broll.vlm.passes.scene_pass import parse_result
    raw = {"scene_type": "INTERIOR", "location": "studio", "time_of_day": "DAY",
           "description": "test", "confidence": 0.9}
    result = parse_result(raw)
    for key in ("scene_type", "location", "time_of_day", "description", "confidence", "pass_name"):
        assert key in result, f"Missing key: {key}"


def test_action_pass_result_has_required_keys():
    from broll.vlm.passes.action_pass import parse_result
    raw = {"primary_action": "speaking", "secondary_actions": [], "subject_count": 1,
           "activity_intensity": "LOW", "confidence": 0.8}
    result = parse_result(raw)
    for key in ("primary_action", "secondary_actions", "subject_count", "activity_intensity", "pass_name"):
        assert key in result


def test_motion_pass_result_has_required_keys():
    from broll.vlm.passes.motion_pass import parse_result
    raw = {"camera_movement": "STATIC", "motion_energy": 0.1, "diversity_score": 0.5,
           "shot_type": "MEDIUM", "composition_quality": 0.8, "confidence": 0.9}
    result = parse_result(raw)
    for key in ("camera_movement", "motion_energy", "diversity_score", "shot_type", "pass_name"):
        assert key in result


def test_technical_pass_result_has_required_keys():
    from broll.vlm.passes.technical_pass import parse_result
    raw = {"sharpness": 0.9, "exposure": 0.8, "noise_score": 0.9, "colour_grading": "NATURAL",
           "artifacts": [], "overall_quality": 0.85, "broadcast_safe": True, "confidence": 0.9}
    result = parse_result(raw)
    for key in ("sharpness", "exposure", "noise_score", "overall_quality", "pass_name"):
        assert key in result


def test_emotion_pass_result_has_required_keys():
    from broll.vlm.passes.emotion_pass import parse_result
    raw = {"dominant_emotion": "NEUTRAL", "emotional_intensity": 0.5, "mood_valence": "NEUTRAL",
           "engagement_level": 0.6, "per_person_emotions": [], "confidence": 0.7}
    result = parse_result(raw)
    for key in ("dominant_emotion", "emotional_intensity", "mood_valence", "pass_name"):
        assert key in result


# ── vlm_stage integration ──────────────────────────────────────────────────────

def test_vlm_stage_populates_all_fields(stub_task):
    """vlm_stage must populate all 5 vlm_* cursor fields."""
    from broll.queue.worker import vlm_stage

    cursor = asyncio.run(
        vlm_stage(stub_task, pool=None, measure_speedup=False)
    )

    for field in ("vlm_scene", "vlm_action", "vlm_motion", "vlm_technical", "vlm_emotion"):
        assert field in cursor, f"vlm_stage did not populate {field}"
        assert isinstance(cursor[field], dict), f"{field} must be a dict"


def test_vlm_stage_speedup_output(stub_task, capsys):
    """With measure_speedup=True, vlm_stage prints valid JSON to stdout."""
    from broll.queue.worker import vlm_stage
    import json

    asyncio.run(
        vlm_stage(stub_task, pool=None, measure_speedup=True)
    )

    captured = capsys.readouterr()
    data = json.loads(captured.out)
    assert "parallel_passes" in data
    assert "sequential_passes" in data
    assert "speedup_factor" in data
    assert data["parallel_passes"] == ["scene", "action", "motion", "technical"]
    assert data["sequential_passes"] == ["emotion"]


# ── Architecture invariant: no pass imports httpx ─────────────────────────────

def test_no_pass_imports_httpx_directly():
    """
    Architecture rule: passes must NOT import httpx.
    All HTTP goes through infrastructure/ai/vlm_client.py only.
    """
    passes_dir = Path(__file__).parent.parent / "vlm" / "passes"
    violations = []

    for py_file in passes_dir.glob("*.py"):
        if py_file.name.startswith("_"):
            continue
        source = py_file.read_text(encoding="utf-8")
        try:
            tree = ast.parse(source)
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                names = []
                if isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom):
                    names = [node.module or ""]
                if any("httpx" in name for name in names):
                    violations.append(f"{py_file.name}: imports httpx directly")

    assert violations == [], f"Architecture violation — passes import httpx: {violations}"
