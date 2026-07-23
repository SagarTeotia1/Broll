"""
Submit a video URL to the BRoll pipeline for end-to-end processing.

Usage:
    python -m scripts.submit_video --url https://example.com/video.mp4 \
        --client-id my_client --project-id proj_001

    # With stub flags for testing (no GPU / storage needed):
    STUB_STORAGE=true STUB_VLM=true STUB_AUDIO=true python -m scripts.submit_video \
        --url https://example.com/video.mp4 --client-id test --project-id test_proj

The script:
  1. Loads .env
  2. Connects to Supabase Postgres
  3. Creates/upserts the project row (required by tasks.project_id FK)
  4. Enqueues a task with the video URL as original_uri
  5. Prints the task_id for tracking
"""
from __future__ import annotations

import argparse
import asyncio
import logging
import sys
import uuid
from pathlib import Path

# Load .env before any broll imports so env vars are available
from dotenv import load_dotenv
load_dotenv(Path(__file__).parent.parent / ".env")

import os

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
log = logging.getLogger("submit_video")


async def main() -> None:
    parser = argparse.ArgumentParser(description="Submit a video URL to the BRoll pipeline")
    parser.add_argument("--url", required=True, help="HTTP(S) URL or r2:// URI of the source video")
    parser.add_argument("--client-id", required=True, help="Client identifier (namespaces chunk IDs)")
    parser.add_argument("--project-id", help="Project UUID (defaults to a new UUID)")
    parser.add_argument("--title", default="Untitled", help="Project title")
    parser.add_argument("--priority", type=int, default=5, help="Task priority 1-10 (1=highest)")
    parser.add_argument("--run", action="store_true", help="Also run the pipeline in-process (dev mode)")
    args = parser.parse_args()

    project_id = args.project_id or str(uuid.uuid4())
    db_url = os.environ.get("DATABASE_URL", "")
    if not db_url:
        log.error("DATABASE_URL not set — check .env")
        sys.exit(1)

    from broll.memory.store import make_pool, upsert_project
    from broll.queue.tasks import create_task

    pool = await make_pool(db_url, min_size=1, max_size=2)
    try:
        # Project must exist before task FK insert
        await upsert_project(pool, project_id, args.client_id, title=args.title)

        task = await create_task(
            pool=pool,
            project_id=project_id,
            client_id=args.client_id,
            proxy_uri=args.url,   # ingest_stage downloads and normalises from here
            wav_uri="",           # ingest_stage extracts WAV; empty is valid sentinel
            original_uri=args.url,
            priority=args.priority,
        )
    finally:
        await pool.close()

    print(f"\nTask enqueued successfully")
    print(f"  task_id    : {task.task_id}")
    print(f"  project_id : {project_id}")
    print(f"  client_id  : {args.client_id}")
    print(f"  video_url  : {args.url}")
    print(f"\nTo run the worker:")
    print(f"  python -m broll.queue.worker")
    print(f"\nTo monitor progress:")
    print(f"  psql $DATABASE_URL -c \"SELECT task_id, status, updated_at FROM tasks WHERE task_id='{task.task_id}'\"")

    if args.run:
        log.info("--run flag set: running worker loop (will pick up task %s)", task.task_id)
        from broll.queue.worker import run_worker
        from broll.queue.tasks import default_stages
        pool2 = await make_pool(db_url, min_size=1, max_size=4)
        try:
            # Polls until cancelled; Ctrl-C after task completes
            await run_worker(pool2, stages=default_stages())
        finally:
            await pool2.close()


if __name__ == "__main__":
    asyncio.run(main())
