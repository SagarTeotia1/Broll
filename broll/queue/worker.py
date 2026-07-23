"""
Async worker loop: claim → run stages → update cursor → mark done.

Stages (in order):
  1. ingest    — download source video, normalize, upload proxy+WAV to R2, extract keyframes
  2. vlm       — parallel VLM passes (scene, action, motion, technical, emotion)
  3. audio     — VAD, beats, events, LUFS, room tone
  4. shots     — TransNetV2 shot boundaries + chunking
  5. speech    — ASR + forced alignment + diarization
  6. face      — YuNet face detection + SFace recognition
  7. embedding — DINOv2 + SigLIP embeddings → Qdrant upsert
  8. brain_qa  — edit priority scoring + QA gate

Stateless — all state lives in Postgres. Safe for spot/preemptible instances.

CLI:
    python -m broll.queue.worker                      # production loop
    python -m broll.queue.worker --measure-speedup    # Phase 2 gate
    python -m broll.queue.worker --task-id <uuid> --measure-speedup
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import pathlib
import socket
import sys
import tempfile
import time
import uuid as _uuid_mod
from typing import Any, Callable, Coroutine, Dict, List, Optional, Tuple

from psycopg_pool import AsyncConnectionPool

from broll.infrastructure.ai.vlm_client import get_client
from broll.memory.store import (
    claim_task,
    mark_done,
    mark_failed,
    update_cursor,
)
from broll.vlm.client import PassRequest, batch_infer
from broll.vlm.passes import (
    action_pass,
    emotion_pass,
    motion_pass,
    scene_pass,
    technical_pass,
)

log = logging.getLogger(__name__)

WORKER_ID: str = os.environ.get("WORKER_ID", socket.gethostname())
POLL_INTERVAL_S: float = float(os.environ.get("POLL_INTERVAL_S", "2.0"))
STUB_VLM: bool = os.environ.get("STUB_VLM", "").lower() in ("1", "true", "yes")
STUB_AUDIO: bool = os.environ.get("STUB_AUDIO", "").lower() in ("1", "true", "yes")
STUB_SHOTS: bool = os.environ.get("STUB_SHOTS", "").lower() in ("1", "true", "yes")
STUB_ASR: bool = os.environ.get("STUB_ASR", "").lower() in ("1", "true", "yes")
STUB_FACES: bool = os.environ.get("STUB_FACES", "").lower() in ("1", "true", "yes")
STUB_EMBEDDING: bool = os.environ.get("STUB_EMBEDDING", "").lower() in ("1", "true", "yes")
STUB_STORAGE: bool = os.environ.get("STUB_STORAGE", "").lower() in ("1", "true", "yes")

PipelineStage = Callable[
    [Dict[str, Any], AsyncConnectionPool],
    Coroutine[Any, Any, Dict[str, Any]],
]


# ── Temp directory helpers ─────────────────────────────────────────────────────

def _task_tmpdir(task_id: str) -> pathlib.Path:
    """Persistent per-task temp dir. Survives worker restarts (crash-resumability)."""
    base = pathlib.Path(tempfile.gettempdir()) / "broll_tasks" / task_id
    base.mkdir(parents=True, exist_ok=True)
    return base


# ── Stage 1: Ingest ───────────────────────────────────────────────────────────

async def ingest_stage(task: Dict[str, Any], pool: AsyncConnectionPool) -> Dict[str, Any]:
    """
    Download source video from URL/R2 → normalize → upload proxy+WAV to R2 → keyframes.
    Populates cursor with local paths and R2 URIs for downstream stages.
    """
    from broll.ingest.probe import probe_media
    from broll.ingest.normalise import (
        normalise_proxy, normalise_wav, validate_proxy, validate_wav, ValidationError,
    )
    from broll.ingest.proxy import extract_and_upload
    from broll.ingest.hash import compute_chunk_id as _compute_chunk_id
    from broll.infrastructure.storage import upload_file, download_file

    cursor: Dict[str, Any] = task.get("phase_cursor") or {}
    task_id = str(task["task_id"])
    client_id = task["client_id"]
    project_id = task["project_id"]
    source_url: str = task.get("proxy_uri", "")

    tmpdir = _task_tmpdir(task_id)
    local_source = str(tmpdir / "source_video.mp4")
    local_proxy  = str(tmpdir / "proxy.mp4")
    local_wav    = str(tmpdir / "audio.wav")

    if STUB_STORAGE:
        # Stub mode: skip download/upload, populate cursor with fake URIs
        cursor.update({
            "proxy_r2_uri": f"r2://broll-stub/proxies/{task_id}.mp4",
            "wav_r2_uri":   f"r2://broll-stub/audio/{task_id}.wav",
            "wav_path":     local_wav,
            "keyframe_uris": [f"r2://broll-stub/keyframes/{task_id}/frame_{i:04d}.jpg" for i in range(3)],
            "keyframe_paths": [],
            "duration": 10.0,
            "fps": 30.0,
            "width": 1920,
            "height": 1080,
            "chunk_id": _compute_chunk_id(client_id, source_url, 0.0, 10.0),
            "tc_in":    0.0,
            "tc_out":   10.0,
        })
        return cursor

    # ── Download source video ──────────────────────────────────────────────────
    if not pathlib.Path(local_source).exists():
        if source_url.startswith(("http://", "https://")):
            import httpx  # type: ignore
            log.info("Downloading %s ...", source_url)
            async with httpx.AsyncClient(timeout=600, follow_redirects=True) as http:
                async with http.stream("GET", source_url) as resp:
                    resp.raise_for_status()
                    with open(local_source, "wb") as fh:
                        async for chunk in resp.aiter_bytes(1024 * 1024):
                            fh.write(chunk)
        elif source_url.startswith("r2://"):
            download_file(source_url, local_source)
        else:
            local_source = source_url  # local path — CI / testing

    # ── Probe ─────────────────────────────────────────────────────────────────
    probe = await asyncio.get_event_loop().run_in_executor(None, probe_media, local_source)
    log.info("Probe: duration=%.1fs fps=%.3f %dx%d codec=%s",
             probe.duration, probe.fps, probe.width, probe.height, probe.codec)

    # ── Normalize proxy (1080p H.264 30fps) ───────────────────────────────────
    if not pathlib.Path(local_proxy).exists():
        try:
            validate_proxy(probe)
            import shutil
            shutil.copy2(local_source, local_proxy)
        except ValidationError:
            await asyncio.get_event_loop().run_in_executor(
                None, normalise_proxy, local_source, local_proxy
            )

    # ── Extract 16kHz mono WAV ────────────────────────────────────────────────
    if not pathlib.Path(local_wav).exists():
        await asyncio.get_event_loop().run_in_executor(
            None, normalise_wav, local_source, local_wav
        )

    # ── Upload proxy + WAV to R2 ───────────────────────────────────────────────
    proxy_key = f"proxies/{client_id}/{project_id}/{task_id}.mp4"
    wav_key   = f"audio/{client_id}/{project_id}/{task_id}.wav"
    proxy_r2_uri = upload_file(local_proxy, proxy_key, content_type="video/mp4")
    wav_r2_uri   = upload_file(local_wav,   wav_key,   content_type="audio/wav")
    log.info("Uploaded proxy=%s wav=%s", proxy_r2_uri, wav_r2_uri)

    # ── Extract keyframes → R2 ────────────────────────────────────────────────
    reprobe = await asyncio.get_event_loop().run_in_executor(None, probe_media, local_proxy)
    keyframe_uris: List[str] = await asyncio.get_event_loop().run_in_executor(
        None,
        lambda: extract_and_upload(local_proxy, client_id, project_id,
                                   _compute_chunk_id(client_id, source_url, 0.0, reprobe.duration),
                                   duration=reprobe.duration),
    )
    log.info("Extracted %d keyframes", len(keyframe_uris))

    # ── Download keyframes locally for vision stages ──────────────────────────
    kf_dir = tmpdir / "keyframes"
    kf_dir.mkdir(exist_ok=True)
    local_kf_paths: List[str] = []
    for i, uri in enumerate(keyframe_uris):
        local_kf = str(kf_dir / f"frame_{i:04d}.jpg")
        if not pathlib.Path(local_kf).exists():
            download_file(uri, local_kf)
        local_kf_paths.append(local_kf)

    chunk_id = _compute_chunk_id(client_id, source_url, 0.0, reprobe.duration)
    cursor.update({
        "proxy_r2_uri":   proxy_r2_uri,
        "wav_r2_uri":     wav_r2_uri,
        "wav_path":       local_wav,
        "keyframe_uris":  keyframe_uris,
        "keyframe_paths": local_kf_paths,
        "duration":       reprobe.duration,
        "fps":            reprobe.fps,
        "width":          reprobe.width,
        "height":         reprobe.height,
        "chunk_id":       chunk_id,
        "tc_in":          0.0,
        "tc_out":         reprobe.duration,
    })
    return cursor


# ── Stage 2: VLM ──────────────────────────────────────────────────────────────

async def vlm_stage(
    task: Dict[str, Any],
    pool: AsyncConnectionPool,
    measure_speedup: bool = False,
) -> Dict[str, Any]:
    """
    Run all independent VLM passes concurrently, then sequential emotion pass.

    Parallel:   scene, action, motion, technical  (no data dependencies)
    Sequential: emotion  (depends on face_ids populated in face stage)
    """
    from broll.memory.schemas import ChunkNode, ProvenanceBlock

    cursor: Dict[str, Any] = task.get("phase_cursor") or {}

    stub_chunk = ChunkNode(
        chunk_id=cursor.get("chunk_id", "stub"),
        project_id=task["project_id"],
        client_id=task["client_id"],
        task_id=str(task["task_id"]),
        tc_in=0.0,
        tc_out=cursor.get("duration", 1.0),
        provenance=ProvenanceBlock.stub("vlm_stage_context"),
    )

    keyframe_uris: List[str] = cursor.get("keyframe_uris") or []
    if not keyframe_uris and STUB_VLM:
        from broll.ingest.proxy import stub_keyframes
        keyframe_uris = stub_keyframes(stub_chunk.chunk_id, n=3)

    parallel_requests: List[PassRequest] = [
        scene_pass.build_request(keyframe_uris, stub_chunk),
        action_pass.build_request(keyframe_uris, stub_chunk),
        motion_pass.build_request(keyframe_uris, stub_chunk),
        technical_pass.build_request(keyframe_uris, stub_chunk),
    ]

    client = get_client(mock_mode=STUB_VLM)

    t_total_start = time.perf_counter()

    parallel_results, speedup_log = await batch_infer(
        parallel_requests,
        client=client,
        measure_speedup=measure_speedup,
    )
    scene_raw, action_raw, motion_raw, technical_raw = parallel_results

    emotion_request = emotion_pass.build_request(keyframe_uris, stub_chunk)
    emotion_results, _ = await batch_infer([emotion_request], client=client)
    emotion_raw = emotion_results[0]

    total_ms = (time.perf_counter() - t_total_start) * 1000.0

    vlm_results = {
        "vlm_scene":     scene_pass.parse_result(scene_raw),
        "vlm_action":    action_pass.parse_result(action_raw),
        "vlm_motion":    motion_pass.parse_result(motion_raw),
        "vlm_technical": technical_pass.parse_result(technical_raw),
        "vlm_emotion":   emotion_pass.parse_result(emotion_raw),
    }

    if measure_speedup and speedup_log is not None:
        speedup_output = {
            "task_id": str(task.get("task_id", "stub")),
            "parallel_passes": ["scene", "action", "motion", "technical"],
            "sequential_passes": ["emotion"],
            "serial_estimate_ms": speedup_log["serial_estimate_ms"],
            "actual_parallel_ms": speedup_log["actual_parallel_ms"],
            "speedup_factor": speedup_log["speedup_factor"],
            "total_vlm_stage_ms": round(total_ms, 2),
            "passed": speedup_log["speedup_factor"] >= 1.5,
        }
        log.info("SPEEDUP_RESULT: %s", json.dumps(speedup_output))
        print(json.dumps(speedup_output, indent=2))

    cursor.update(vlm_results)
    return cursor


# ── Stage 3: Audio ────────────────────────────────────────────────────────────

async def audio_stage(task: Dict[str, Any], pool: AsyncConnectionPool) -> Dict[str, Any]:
    """
    Phase 6: VAD + beats + events + LUFS + room tone.
    Parallel: LUFS, room tone, VAD.  Sequential: beats (low-speech), events.
    """
    from broll.audio.vad import run_vad
    from broll.audio.beats import run_beat_tracking
    from broll.audio.events import classify_events
    from broll.audio.loudness import measure_lufs
    from broll.audio.roomtone import measure_room_tone

    cursor: Dict[str, Any] = task.get("phase_cursor") or {}

    # Prefer local path set by ingest_stage; fall back to downloading from R2
    wav_path: str = cursor.get("wav_path", "")
    if not wav_path or not pathlib.Path(wav_path).exists():
        if STUB_AUDIO:
            wav_path = ""  # audio modules handle empty path in stub mode
        else:
            wav_uri = cursor.get("wav_r2_uri", task.get("wav_uri", ""))
            if wav_uri:
                from broll.infrastructure.storage import download_file
                task_id = str(task["task_id"])
                tmpdir = _task_tmpdir(task_id)
                wav_path = str(tmpdir / "audio.wav")
                if not pathlib.Path(wav_path).exists():
                    download_file(wav_uri, wav_path)

    results = await asyncio.gather(
        measure_lufs(wav_path),
        measure_room_tone(wav_path),
        run_vad(wav_path),
    )
    audio_lufs, room_tone_db, audio_vad = results

    speech_seconds = sum(end - start for start, end in audio_vad.segments)
    total_seconds = float(cursor.get("duration") or 1.0)  # use video duration, not last VAD segment end
    speech_fraction = speech_seconds / total_seconds if total_seconds > 0 else 0.0

    beat_grid = None
    if speech_fraction < 0.20:
        beat_grid = await run_beat_tracking(wav_path)

    audio_events = await classify_events(wav_path)

    cursor.update({
        "audio_lufs":   audio_lufs,
        "room_tone_db": room_tone_db,
        "audio_vad":    audio_vad.model_dump(),
        "beat_grid":    beat_grid.model_dump() if beat_grid else None,
        "audio_events": [e.model_dump() for e in audio_events],
    })
    return cursor


# ── Stage 4: Shots ────────────────────────────────────────────────────────────

async def shots_stage(task: Dict[str, Any], pool: AsyncConnectionPool) -> Dict[str, Any]:
    """Phase 7: TransNetV2 shot boundaries + shot-aligned chunking."""
    from broll.planner.shots import detect_shot_boundaries, boundaries_to_chunks
    from broll.planner.chunker import classify_montage

    cursor: Dict[str, Any] = task.get("phase_cursor") or {}
    task_id = str(task["task_id"])
    duration: float = cursor.get("duration", 0.0)

    local_proxy = str(_task_tmpdir(task_id) / "proxy.mp4")
    if not pathlib.Path(local_proxy).exists() and not STUB_SHOTS:
        from broll.infrastructure.storage import download_file
        proxy_uri = cursor.get("proxy_r2_uri", task.get("proxy_uri", ""))
        download_file(proxy_uri, local_proxy)

    proxy_path = local_proxy if pathlib.Path(local_proxy).exists() else "stub_proxy.mp4"
    boundaries = await asyncio.get_event_loop().run_in_executor(
        None, detect_shot_boundaries, proxy_path
    )

    is_montage = classify_montage(boundaries)
    time_ranges = boundaries_to_chunks(boundaries, duration) if duration > 0 else []

    cursor.update({
        "shot_boundaries": [
            {"timestamp_s": b.timestamp_s, "confidence": b.confidence} for b in boundaries
        ],
        "time_ranges": [[tc_in, tc_out] for tc_in, tc_out in time_ranges],
        "is_montage": is_montage,
        "chunk_type": "MONTAGE" if is_montage else "UNKNOWN",
    })
    return cursor


# ── Stage 5: Speech ───────────────────────────────────────────────────────────

async def speech_stage(task: Dict[str, Any], pool: AsyncConnectionPool) -> Dict[str, Any]:
    """Phase 5b: ASR → forced alignment → diarization."""
    from broll.speech.asr import transcribe
    from broll.speech.align import align_words
    from broll.speech.diarize import diarize

    cursor: Dict[str, Any] = task.get("phase_cursor") or {}
    task_id = str(task["task_id"])

    wav_path: str = cursor.get("wav_path", "")
    if not wav_path or not pathlib.Path(wav_path).exists():
        if STUB_ASR:
            wav_path = ""
        else:
            wav_uri = cursor.get("wav_r2_uri", task.get("wav_uri", ""))
            if wav_uri:
                from broll.infrastructure.storage import download_file
                tmpdir = _task_tmpdir(task_id)
                wav_path = str(tmpdir / "audio.wav")
                if not pathlib.Path(wav_path).exists():
                    download_file(wav_uri, wav_path)

    asr_result = await transcribe(wav_path, language="auto")

    words = asr_result.get("words", [])
    if words and wav_path:
        words = await align_words(wav_path, asr_result["transcript"], asr_result["language"], words)

    speakers = await diarize(wav_path)

    cursor.update({
        "transcript":       asr_result.get("transcript", ""),
        "words":            words,
        "language":         asr_result.get("language", "auto"),
        "confidence_mean":  asr_result.get("confidence_mean", 0.0),
        "speaker_segments": speakers,
    })
    return cursor


# ── Stage 6: Face ─────────────────────────────────────────────────────────────

async def face_stage(task: Dict[str, Any], pool: AsyncConnectionPool) -> Dict[str, Any]:
    """Phase 10: YuNet face detection on keyframes."""
    from broll.vision.faces import build_face_tracks

    cursor: Dict[str, Any] = task.get("phase_cursor") or {}
    keyframe_paths: List[str] = cursor.get("keyframe_paths", [])
    project_id = task.get("project_id", "stub_project")
    client_id  = task.get("client_id", "stub_client")

    if not keyframe_paths and not STUB_FACES:
        log.warning("face_stage: no keyframe_paths in cursor — skipping face detection")
        cursor["face_tracks"] = []
        return cursor

    face_tracks = build_face_tracks(keyframe_paths, project_id, client_id)
    cursor["face_tracks"] = [ft.model_dump() for ft in face_tracks]
    return cursor


# ── Stage 7: Embedding ────────────────────────────────────────────────────────

async def embedding_stage(task: Dict[str, Any], pool: AsyncConnectionPool) -> Dict[str, Any]:
    """Phase 9: DINOv2 + SigLIP embeddings per keyframe → Qdrant upsert."""
    from broll.vision.dino import embed_keyframe as dino_embed
    from broll.vision.siglip import embed_keyframe as siglip_embed
    from broll.index.qdrant import ensure_collection, upsert_keyframe_vector

    cursor: Dict[str, Any] = task.get("phase_cursor") or {}
    client_id     = task["client_id"]
    project_id    = task["project_id"]
    task_id       = str(task["task_id"])
    keyframe_paths: List[str] = cursor.get("keyframe_paths", [])
    keyframe_uris:  List[str] = cursor.get("keyframe_uris", [])

    if not keyframe_paths and STUB_EMBEDDING:
        from broll.ingest.proxy import stub_keyframes
        keyframe_uris = stub_keyframes(task_id, n=3)
        keyframe_paths = keyframe_uris  # stub paths

    ensure_collection(client_id, "dino",   1024)
    ensure_collection(client_id, "siglip", 1152)

    dino_vecs:   List[List[float]] = []
    siglip_vecs: List[List[float]] = []

    loop = asyncio.get_event_loop()
    for i, (kf_path, kf_uri) in enumerate(zip(keyframe_paths, keyframe_uris)):
        dino_vec   = await loop.run_in_executor(None, dino_embed, kf_path)
        siglip_vec = await loop.run_in_executor(None, siglip_embed, kf_path)
        dino_vecs.append(dino_vec)
        siglip_vecs.append(siglip_vec)

        payload = {
            "chunk_id":    cursor.get("chunk_id", task_id),
            "client_id":   client_id,
            "project_id":  project_id,
            "keyframe_uri": kf_uri,
            "frame_index": i,
        }
        point_id = str(_uuid_mod.uuid5(_uuid_mod.NAMESPACE_DNS, f"{task_id}_{i}"))
        upsert_keyframe_vector(client_id, "dino",   point_id, dino_vec,   payload)
        upsert_keyframe_vector(client_id, "siglip", point_id, siglip_vec, payload)

    cursor["embedding_dino"]   = dino_vecs[0]   if dino_vecs   else []
    cursor["embedding_siglip"] = siglip_vecs[0] if siglip_vecs else []
    return cursor


# ── Stage 8: Brain / QA ───────────────────────────────────────────────────────

async def brain_qa_stage(task: Dict[str, Any], pool: AsyncConnectionPool) -> Dict[str, Any]:
    """Phase 11: Edit brain scoring + QA gate."""
    from broll.edit.brain import run_brain
    from broll.edit.qa import apply_qa
    from broll.memory.schemas import ChunkNode, ProvenanceBlock

    cursor: Dict[str, Any] = task.get("phase_cursor") or {}

    chunk = ChunkNode(
        chunk_id=cursor.get("chunk_id", str(task.get("task_id", "stub"))),
        project_id=task.get("project_id", "stub"),
        client_id=task.get("client_id", "stub"),
        task_id=str(task.get("task_id", "stub")),
        tc_in=float(cursor.get("tc_in", 0.0)),
        tc_out=float(cursor.get("tc_out", cursor.get("duration", 5.0))),
        provenance=ProvenanceBlock.stub("brain_qa_stage"),
    )
    chunk = run_brain(chunk)
    chunk = apply_qa(chunk)

    cursor["edit_priority"]  = chunk.edit_priority
    cursor["qa_passed"]      = chunk.qa_passed
    cursor["candidate_in"]   = chunk.candidate_in
    cursor["candidate_out"]  = chunk.candidate_out
    return cursor


# ── Main worker loop ───────────────────────────────────────────────────────────

async def run_worker(
    pool: AsyncConnectionPool,
    stages: List[Tuple[str, PipelineStage]],
) -> None:
    """
    Main worker loop. Polls indefinitely until cancelled.
    Stages already in phase_cursor are skipped (crash-resume support).
    """
    log.info(
        "Worker %s started (poll=%.1fs, stages=%d)", WORKER_ID, POLL_INTERVAL_S, len(stages)
    )

    while True:
        task = await claim_task(pool, WORKER_ID)
        if task is None:
            await asyncio.sleep(POLL_INTERVAL_S)
            continue

        task_id: str = str(task["task_id"])
        cursor: Dict[str, Any] = task.get("phase_cursor") or {}
        log.info(
            "Claimed task %s (project=%s, priority=%s)",
            task_id, task["project_id"], task["priority"],
        )

        current_stage = "<init>"
        try:
            for stage_name, stage_fn in stages:
                if cursor.get(stage_name) == "done":
                    log.debug("  Skip %s (done)", stage_name)
                    continue

                current_stage = stage_name
                log.info("  Stage: %s", stage_name)
                cursor = await stage_fn(task, pool)
                cursor[stage_name] = "done"
                task["phase_cursor"] = cursor  # propagate live cursor to subsequent stages
                await update_cursor(pool, task_id, cursor)

            await mark_done(pool, task_id)
            log.info("Task %s complete.", task_id)

        except asyncio.CancelledError:
            log.warning("Task %s cancelled at stage %s", task_id, current_stage)
            raise

        except Exception as exc:
            log.exception("Task %s FAILED at stage %s: %s", task_id, current_stage, exc)
            await mark_failed(pool, task_id, f"{current_stage}: {exc}")


# ── Speedup measurement (Phase 2 gate) ────────────────────────────────────────

async def _run_speedup_check(task_id: Optional[str] = None) -> None:
    """Run VLM stage in stub mode and print speedup JSON. No DB required."""
    stub_task: Dict[str, Any] = {
        "task_id": task_id or "3fa85f64-5717-4562-b3fc-2c963f66afa6",
        "project_id": "stub-project",
        "client_id": "stub-client",
        "proxy_uri": "r2://stub/stub_proxy.mp4",
        "wav_uri": "r2://stub/stub.wav",
        "phase_cursor": {},
        "priority": 5,
    }
    os.environ["STUB_VLM"] = "true"
    import importlib
    import broll.vlm.client as _vc
    importlib.reload(_vc)

    await vlm_stage(stub_task, pool=None, measure_speedup=True)  # type: ignore[arg-type]


def main() -> None:
    # Load .env FIRST — before any module reads os.environ at import time
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass  # dotenv optional — env vars can be pre-set by the OS / container

    parser = argparse.ArgumentParser(description="BRoll Pipeline Worker")
    parser.add_argument("--measure-speedup", action="store_true",
                        help="Print Phase 2 speedup JSON and exit (no DB needed)")
    parser.add_argument("--task-id", default=None, help="Specific task UUID for speedup check")
    parser.add_argument("--log-level", default=os.environ.get("LOG_LEVEL", "INFO"))
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )

    if args.measure_speedup:
        asyncio.run(_run_speedup_check(task_id=args.task_id))
        return

    db_url = os.environ.get("DATABASE_URL")
    if not db_url:
        log.error("DATABASE_URL not set. Set it in .env or the environment.")
        sys.exit(1)
    db_url = db_url.replace("postgresql+psycopg://", "postgresql://")

    from broll.queue.tasks import default_stages
    from broll.memory.store import make_pool

    async def _main() -> None:
        pool = await make_pool(db_url, min_size=1, max_size=4)
        try:
            await run_worker(pool, default_stages())
        finally:
            await pool.close()

    asyncio.run(_main())


if __name__ == "__main__":
    main()
