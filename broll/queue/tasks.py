"""Task creation helpers wrapping memory.store.enqueue_task."""

from __future__ import annotations

import logging
import uuid
from typing import Optional

from psycopg_pool import AsyncConnectionPool

from broll.memory.schemas import TaskRow
from broll.memory.store import enqueue_task

log = logging.getLogger(__name__)


async def create_task(
    pool: AsyncConnectionPool,
    project_id: str,
    client_id: str,
    proxy_uri: str,
    wav_uri: str,
    original_uri: Optional[str] = None,
    priority: int = 5,
    max_retries: int = 3,
) -> TaskRow:
    """
    Create and enqueue a new analysis task.
    Returns the TaskRow (with generated task_id).
    Enqueue is idempotent — re-calling with same task_id is a no-op.
    """
    task = TaskRow(
        task_id=str(uuid.uuid4()),
        project_id=project_id,
        client_id=client_id,
        proxy_uri=proxy_uri,
        wav_uri=wav_uri,
        original_uri=original_uri,
        priority=priority,
        max_retries=max_retries,
    )
    await enqueue_task(pool, task)
    log.info(
        "Enqueued task %s for project %s (priority=%d)",
        task.task_id, project_id, priority,
    )
    return task


def default_stages():
    """
    Return the default ordered pipeline stages for production workers.
    Each stage is (name, async_fn(task, pool) -> cursor_dict).
    """
    from broll.queue.worker import (
        ingest_stage,
        vlm_stage,
        audio_stage,
        shots_stage,
        speech_stage,
        face_stage,
        embedding_stage,
        brain_qa_stage,
    )

    async def _vlm(task, pool):
        return await vlm_stage(task, pool, measure_speedup=False)

    return [
        ("ingest",    ingest_stage),
        ("vlm",       _vlm),
        ("audio",     audio_stage),
        ("shots",     shots_stage),
        ("speech",    speech_stage),
        ("face",      face_stage),
        ("embedding", embedding_stage),
        ("brain_qa",  brain_qa_stage),
    ]
