"""
Integration tests for broll/memory/store.py.
Requires a real Postgres instance via TEST_DATABASE_URL env var.
Skipped if TEST_DATABASE_URL is not set (allows CI without a DB).

Run with: pytest tests/test_store.py -v
"""

import os
import uuid

import pytest
import pytest_asyncio

from broll.memory.schemas import ChunkNode, ProvenanceBlock, TaskRow
from broll.memory.store import (
    claim_task,
    enqueue_task,
    get_chunk_node,
    get_task,
    make_pool,
    mark_done,
    mark_failed,
    update_cursor,
    upsert_chunk_node,
)
from broll.ingest.hash import compute_chunk_id

# Skip all tests if TEST_DATABASE_URL is not configured
pytestmark = pytest.mark.skipif(
    not os.environ.get("TEST_DATABASE_URL"),
    reason="TEST_DATABASE_URL not set — skipping integration tests",
)


@pytest_asyncio.fixture
async def pool():
    """Create a connection pool for each test."""
    db_url = os.environ["TEST_DATABASE_URL"]
    p = await make_pool(db_url, min_size=1, max_size=3)
    yield p
    await p.close()


@pytest_asyncio.fixture
async def project_id(pool) -> str:
    """Insert a test project and return its ID."""
    test_id = str(uuid.uuid4())
    async with pool.connection() as conn:
        row = await conn.execute(
            "INSERT INTO projects (client_id, title) VALUES (%s, %s) RETURNING project_id",
            (f"test_client_{test_id[:8]}", f"Test Project {test_id[:8]}"),
        )
        result = await row.fetchone()
    return str(result[0])


# ──────────────────────────────────────────────────────────────
# Task queue tests
# ──────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_enqueue_claim_complete(pool, project_id):
    """Full lifecycle: enqueue → claim → mark done."""
    task = TaskRow(
        task_id=str(uuid.uuid4()),
        project_id=project_id,
        client_id="test_client",
        proxy_uri="gs://bucket/proxy.mp4",
        wav_uri="gs://bucket/audio.wav",
    )
    await enqueue_task(pool, task)

    claimed = await claim_task(pool, "test_worker")
    assert claimed is not None
    assert claimed["task_id"] == task.task_id
    assert claimed["status"] == "claimed"

    await mark_done(pool, task.task_id)
    row = await get_task(pool, task.task_id)
    assert row["status"] == "done"
    assert row["completed_at"] is not None


@pytest.mark.asyncio
async def test_enqueue_idempotent(pool, project_id):
    """Re-enqueueing the same task_id is a no-op."""
    task = TaskRow(
        task_id=str(uuid.uuid4()),
        project_id=project_id,
        client_id="test_client",
        proxy_uri="gs://bucket/proxy.mp4",
        wav_uri="gs://bucket/audio.wav",
    )
    await enqueue_task(pool, task)
    await enqueue_task(pool, task)  # should not raise or duplicate

    # Claim once
    claimed = await claim_task(pool, "w1")
    assert claimed is not None
    # Second claim should find nothing (only one task)
    none = await claim_task(pool, "w2")
    assert none is None


@pytest.mark.asyncio
async def test_cursor_resume(pool, project_id):
    """Phase cursor persists — crashed worker picks up where it left off."""
    task = TaskRow(
        task_id=str(uuid.uuid4()),
        project_id=project_id,
        client_id="test_client",
        proxy_uri="gs://bucket/proxy.mp4",
        wav_uri="gs://bucket/audio.wav",
    )
    await enqueue_task(pool, task)
    await claim_task(pool, "worker_a")

    cursor = {"ingest": "done", "shot_detection": "done"}
    await update_cursor(pool, task.task_id, cursor)

    row = await get_task(pool, task.task_id)
    assert row["phase_cursor"]["ingest"] == "done"
    assert row["phase_cursor"]["shot_detection"] == "done"
    assert row["status"] == "running"


@pytest.mark.asyncio
async def test_failed_task_retry(pool, project_id):
    """Failed task under max_retries resets to pending."""
    task = TaskRow(
        task_id=str(uuid.uuid4()),
        project_id=project_id,
        client_id="test_client",
        proxy_uri="gs://bucket/proxy.mp4",
        wav_uri="gs://bucket/audio.wav",
        max_retries=3,
    )
    await enqueue_task(pool, task)
    await claim_task(pool, "worker_a")
    await mark_failed(pool, task.task_id, "simulated error", increment_retry=True)

    row = await get_task(pool, task.task_id)
    assert row["status"] == "pending"  # back to pending for retry
    assert row["retry_count"] == 1
    assert "simulated error" in (row["error_msg"] or "")


@pytest.mark.asyncio
async def test_failed_task_dead(pool, project_id):
    """Task marked failed when retry_count reaches max_retries."""
    task = TaskRow(
        task_id=str(uuid.uuid4()),
        project_id=project_id,
        client_id="test_client",
        proxy_uri="gs://bucket/proxy.mp4",
        wav_uri="gs://bucket/audio.wav",
        max_retries=1,
    )
    await enqueue_task(pool, task)
    await claim_task(pool, "worker_a")
    await mark_failed(pool, task.task_id, "fatal error", increment_retry=True)

    row = await get_task(pool, task.task_id)
    assert row["status"] == "failed"


# ──────────────────────────────────────────────────────────────
# Chunk node tests
# ──────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_upsert_chunk_node(pool, project_id):
    """ChunkNode write → read roundtrip with provenance."""
    chunk_id = compute_chunk_id("test_client", "gs://bucket/proxy.mp4", 0.0, 12.4)
    node = ChunkNode(
        chunk_id=chunk_id,
        project_id=project_id,
        client_id="test_client",
        tc_in=0.0,
        tc_out=12.4,
        chunk_type="BROLL",
        tier="PREMIUM",
        transcript=None,
        provenance=ProvenanceBlock.stub("test_phase1"),
    )
    await upsert_chunk_node(pool, node)

    row = await get_chunk_node(pool, chunk_id)
    assert row is not None
    assert row["chunk_id"] == chunk_id
    assert row["chunk_type"] == "BROLL"
    assert row["tier"] == "PREMIUM"
    assert row["provenance"]["pass_name"] == "test_phase1"


@pytest.mark.asyncio
async def test_upsert_chunk_node_idempotent(pool, project_id):
    """Upserting the same chunk twice updates in place — no duplicate rows."""
    chunk_id = compute_chunk_id("test_client", "gs://bucket/proxy.mp4", 24.0, 36.0)
    node = ChunkNode(
        chunk_id=chunk_id,
        project_id=project_id,
        client_id="test_client",
        tc_in=24.0,
        tc_out=36.0,
        chunk_type="UNKNOWN",
        provenance=ProvenanceBlock.stub("first"),
    )
    await upsert_chunk_node(pool, node)

    # Update: change chunk_type and provenance
    node2 = node.model_copy(update={
        "chunk_type": "INTERVIEW",
        "provenance": ProvenanceBlock.stub("second"),
    })
    await upsert_chunk_node(pool, node2)

    row = await get_chunk_node(pool, chunk_id)
    assert row["chunk_type"] == "INTERVIEW"
    assert row["provenance"]["pass_name"] == "second"


@pytest.mark.asyncio
async def test_chunk_duration_property(pool, project_id):
    """ChunkNode.duration computed property returns tc_out - tc_in."""
    node = ChunkNode(
        chunk_id=compute_chunk_id("c", "gs://f.mp4", 5.0, 17.5),
        project_id=project_id,
        client_id="c",
        tc_in=5.0,
        tc_out=17.5,
        provenance=ProvenanceBlock.stub(),
    )
    assert abs(node.duration - 12.5) < 0.001
