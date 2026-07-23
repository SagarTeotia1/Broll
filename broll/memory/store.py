"""
Async Postgres CRUD layer — the only module that touches the database directly.
Uses psycopg3 async + SELECT FOR UPDATE SKIP LOCKED for the task queue.
All other modules import from here.
"""

from __future__ import annotations

import json
import logging
import os
import uuid as _uuid
from typing import Any, Dict, List, Optional

from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from psycopg_pool import AsyncConnectionPool

from broll.memory.schemas import ChunkNode, TaskRow

log = logging.getLogger(__name__)


async def make_pool(
    database_url: Optional[str] = None,
    min_size: int = 1,
    max_size: int = 10,
) -> AsyncConnectionPool:
    """Create and open an async connection pool. Call once per process."""
    url = database_url or os.environ["DATABASE_URL"]
    # psycopg_pool expects a conninfo string, not a SQLAlchemy URL
    conninfo = url.replace("postgresql+psycopg://", "postgresql://")
    pool = AsyncConnectionPool(conninfo, min_size=min_size, max_size=max_size, open=False)
    await pool.open()
    log.info("Connection pool opened (min=%d, max=%d)", min_size, max_size)
    return pool


# ──────────────────────────────────────────────────────────────
# Projects
# ──────────────────────────────────────────────────────────────

async def upsert_project(
    pool: AsyncConnectionPool,
    project_id: str,
    client_id: str,
    title: str = "Untitled",
    footage_type: str = "default",
) -> None:
    """Insert project if not exists. tasks.project_id FK requires this."""
    async with pool.connection() as conn:
        await conn.execute(
            """
            INSERT INTO projects (project_id, client_id, title, footage_type)
            VALUES (%s, %s, %s, %s)
            ON CONFLICT (project_id) DO NOTHING
            """,
            (_uuid.UUID(project_id), client_id, title, footage_type),
        )


# ──────────────────────────────────────────────────────────────
# Task queue
# ──────────────────────────────────────────────────────────────

async def enqueue_task(pool: AsyncConnectionPool, task: TaskRow) -> None:
    """Insert a task in pending state. ON CONFLICT DO NOTHING — idempotent."""
    async with pool.connection() as conn:
        await conn.execute(
            """
            INSERT INTO tasks (
                task_id, project_id, client_id, status, priority,
                proxy_uri, wav_uri, original_uri, max_retries
            ) VALUES (%s, %s, %s, 'pending', %s, %s, %s, %s, %s)
            ON CONFLICT (task_id) DO NOTHING
            """,
            (
                task.task_id, _uuid.UUID(task.project_id), task.client_id,
                task.priority, task.proxy_uri, task.wav_uri,
                task.original_uri, task.max_retries,
            ),
        )


async def claim_task(
    pool: AsyncConnectionPool, worker_id: str
) -> Optional[Dict[str, Any]]:
    """
    Atomically claim the highest-priority pending task.
    SKIP LOCKED ensures no two workers claim the same row.
    Returns None when no pending tasks are available.
    """
    async with pool.connection() as conn:
        async with conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(
                """
                UPDATE tasks SET
                    status = 'claimed',
                    claimed_by = %s,
                    claimed_at = NOW()
                WHERE task_id = (
                    SELECT task_id FROM tasks
                    WHERE status = 'pending'
                    ORDER BY priority ASC, created_at ASC
                    FOR UPDATE SKIP LOCKED
                    LIMIT 1
                )
                RETURNING *
                """,
                (worker_id,),
            )
            row = await cur.fetchone()
            return dict(row) if row else None


async def update_cursor(
    pool: AsyncConnectionPool, task_id: str, cursor: Dict[str, Any]
) -> None:
    """Persist the phase cursor so a restarted worker resumes mid-pipeline."""
    async with pool.connection() as conn:
        await conn.execute(
            """
            UPDATE tasks SET
                phase_cursor = %s,
                status = 'running',
                started_at = COALESCE(started_at, NOW())
            WHERE task_id = %s
            """,
            (Jsonb(cursor), task_id),
        )


async def mark_done(pool: AsyncConnectionPool, task_id: str) -> None:
    """Mark a task as successfully completed."""
    async with pool.connection() as conn:
        await conn.execute(
            "UPDATE tasks SET status = 'done', completed_at = NOW() WHERE task_id = %s",
            (task_id,),
        )


async def mark_failed(
    pool: AsyncConnectionPool,
    task_id: str,
    error: str,
    increment_retry: bool = True,
) -> None:
    """
    Mark a task as failed. If retry_count < max_retries, reset to pending.
    Otherwise mark permanently failed.
    """
    async with pool.connection() as conn:
        if increment_retry:
            await conn.execute(
                """
                UPDATE tasks SET
                    status = CASE
                        WHEN retry_count + 1 >= max_retries THEN 'failed'
                        ELSE 'pending'
                    END,
                    retry_count = retry_count + 1,
                    error_msg = %s,
                    claimed_by = NULL,
                    claimed_at = NULL
                WHERE task_id = %s
                """,
                (error[:2000], task_id),
            )
        else:
            await conn.execute(
                "UPDATE tasks SET status = 'failed', error_msg = %s WHERE task_id = %s",
                (error[:2000], task_id),
            )


async def get_task(
    pool: AsyncConnectionPool, task_id: str
) -> Optional[Dict[str, Any]]:
    """Fetch a single task row by ID."""
    async with pool.connection() as conn:
        async with conn.cursor(row_factory=dict_row) as cur:
            await cur.execute("SELECT * FROM tasks WHERE task_id = %s", (task_id,))
            row = await cur.fetchone()
            return dict(row) if row else None


async def list_tasks(
    pool: AsyncConnectionPool,
    project_id: Optional[str] = None,
    status: Optional[str] = None,
    limit: int = 50,
) -> List[Dict[str, Any]]:
    """List tasks with optional filters."""
    conditions = []
    params: List[Any] = []
    if project_id:
        conditions.append("project_id = %s")
        params.append(project_id)
    if status:
        conditions.append("status = %s")
        params.append(status)
    where = ("WHERE " + " AND ".join(conditions)) if conditions else ""
    params.append(limit)
    async with pool.connection() as conn:
        async with conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(
                f"SELECT * FROM tasks {where} ORDER BY created_at DESC LIMIT %s",
                params,
            )
            return [dict(r) for r in await cur.fetchall()]


# ──────────────────────────────────────────────────────────────
# Chunk node store
# ──────────────────────────────────────────────────────────────

def _jsonb(val: Any) -> Optional[str]:
    """Serialize to JSON string for JSONB columns, or None."""
    if val is None:
        return None
    if isinstance(val, (list, dict)):
        return json.dumps(val)
    return json.dumps(val)


async def upsert_chunk_node(pool: AsyncConnectionPool, node: ChunkNode) -> None:
    """
    Write a ChunkNode to Postgres. Idempotent — ON CONFLICT updates in place.
    Provenance block is always overwritten to reflect the latest analysis run.
    """
    payload = node.model_dump(mode="json")
    face_tracks = _jsonb(payload.get("face_tracks", []))
    keyframe_uris = _jsonb([k["frame_ref"] for k in payload.get("keyframes", [])])

    async with pool.connection() as conn:
        await conn.execute(
            """
            INSERT INTO chunk_nodes (
                chunk_id, project_id, client_id, task_id, schema_version,
                tc_in, tc_out, j_cut_audio_in, l_cut_audio_out,
                candidate_in, candidate_out,
                chunk_type, tier,
                vlm_analysis,
                audio_lufs, audio_vad, audio_events, beat_grid, room_tone_db,
                transcript, words, speaker_id, language,
                keyframe_uris, face_tracks,
                embedding_dino, embedding_siglip,
                sync_group_id, sync_role,
                qa_passed, edit_priority,
                provenance
            ) VALUES (
                %s, %s, %s, %s, %s,
                %s, %s, %s, %s,
                %s, %s,
                %s, %s,
                %s,
                %s, %s, %s, %s, %s,
                %s, %s, %s, %s,
                %s, %s,
                %s, %s,
                %s, %s,
                %s, %s,
                %s
            )
            ON CONFLICT (chunk_id) DO UPDATE SET
                schema_version   = EXCLUDED.schema_version,
                vlm_analysis     = EXCLUDED.vlm_analysis,
                audio_lufs       = EXCLUDED.audio_lufs,
                audio_vad        = EXCLUDED.audio_vad,
                audio_events     = EXCLUDED.audio_events,
                beat_grid        = EXCLUDED.beat_grid,
                room_tone_db     = EXCLUDED.room_tone_db,
                transcript       = EXCLUDED.transcript,
                words            = EXCLUDED.words,
                speaker_id       = EXCLUDED.speaker_id,
                language         = EXCLUDED.language,
                keyframe_uris    = EXCLUDED.keyframe_uris,
                face_tracks      = EXCLUDED.face_tracks,
                embedding_dino   = EXCLUDED.embedding_dino,
                embedding_siglip = EXCLUDED.embedding_siglip,
                sync_group_id    = EXCLUDED.sync_group_id,
                sync_role        = EXCLUDED.sync_role,
                qa_passed        = EXCLUDED.qa_passed,
                edit_priority    = EXCLUDED.edit_priority,
                provenance       = EXCLUDED.provenance,
                updated_at       = NOW()
            """,
            (
                payload["chunk_id"], payload["project_id"], payload["client_id"],
                payload.get("task_id"), payload["schema_version"],
                payload["tc_in"], payload["tc_out"],
                payload.get("j_cut_audio_in"), payload.get("l_cut_audio_out"),
                payload.get("candidate_in"), payload.get("candidate_out"),
                payload["chunk_type"], payload["tier"],
                _jsonb(payload.get("vlm_analysis")),
                payload.get("audio_lufs"),
                _jsonb(payload.get("audio_vad")),
                _jsonb(payload.get("audio_events", [])),
                _jsonb(payload.get("beat_grid")),
                payload.get("room_tone_db"),
                payload.get("transcript"),
                _jsonb(payload.get("words", [])),
                payload.get("speaker_id"),
                payload.get("language"),
                keyframe_uris,
                face_tracks,
                _jsonb(payload.get("embedding_dino")),
                _jsonb(payload.get("embedding_siglip")),
                payload.get("sync_group_id"),
                payload.get("sync_role"),
                payload.get("qa_passed", False),
                payload.get("edit_priority"),
                json.dumps(payload["provenance"]),
            ),
        )


async def get_chunk_node(
    pool: AsyncConnectionPool, chunk_id: str
) -> Optional[Dict[str, Any]]:
    """Fetch a single chunk node by ID."""
    async with pool.connection() as conn:
        async with conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(
                "SELECT * FROM chunk_nodes WHERE chunk_id = %s", (chunk_id,)
            )
            row = await cur.fetchone()
            return dict(row) if row else None


async def list_chunk_nodes(
    pool: AsyncConnectionPool,
    project_id: str,
    chunk_type: Optional[str] = None,
    tier: Optional[str] = None,
    qa_passed: Optional[bool] = None,
    limit: int = 100,
    offset: int = 0,
) -> List[Dict[str, Any]]:
    """List chunk nodes for a project with optional filters."""
    conditions = ["project_id = %s"]
    params: List[Any] = [project_id]
    if chunk_type:
        conditions.append("chunk_type = %s")
        params.append(chunk_type)
    if tier:
        conditions.append("tier = %s")
        params.append(tier)
    if qa_passed is not None:
        conditions.append("qa_passed = %s")
        params.append(qa_passed)
    where = " AND ".join(conditions)
    params += [limit, offset]
    async with pool.connection() as conn:
        async with conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(
                f"SELECT * FROM chunk_nodes WHERE {where} ORDER BY tc_in ASC LIMIT %s OFFSET %s",
                params,
            )
            return [dict(r) for r in await cur.fetchall()]


async def get_project_coverage(
    pool: AsyncConnectionPool, project_id: str
) -> Dict[str, Any]:
    """Coverage summary for a project — used in L3 video rollup."""
    async with pool.connection() as conn:
        async with conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(
                """
                SELECT
                    COUNT(*) AS total_chunks,
                    SUM(CASE WHEN tier = 'PREMIUM' THEN 1 ELSE 0 END) AS premium,
                    SUM(CASE WHEN tier = 'STANDARD' THEN 1 ELSE 0 END) AS standard,
                    SUM(CASE WHEN tier = 'ARCHIVAL' THEN 1 ELSE 0 END) AS archival,
                    SUM(CASE WHEN tier = 'REJECT' THEN 1 ELSE 0 END) AS rejected,
                    SUM(CASE WHEN qa_passed THEN 1 ELSE 0 END) AS qa_passed_count,
                    ROUND(
                        100.0 * SUM(CASE WHEN tier IN ('PREMIUM','STANDARD') THEN 1 ELSE 0 END)
                        / NULLIF(COUNT(*), 0), 1
                    ) AS full_tier_pct
                FROM chunk_nodes
                WHERE project_id = %s
                """,
                (project_id,),
            )
            row = await cur.fetchone()
            return dict(row) if row else {}
