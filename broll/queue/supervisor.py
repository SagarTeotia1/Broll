"""
Multi-worker supervisor. Spawns N async workers sharing one connection pool.
On worker crash: logs exception, backs off 5s, restarts.
All workers share the same stage list and pool — stateless by design.
"""

from __future__ import annotations

import asyncio
import logging
import os
from typing import List, Optional, Tuple

from broll.memory.store import make_pool
from broll.queue.worker import PipelineStage, run_worker

log = logging.getLogger(__name__)

DEFAULT_WORKER_COUNT: int = int(os.environ.get("WORKER_COUNT", "2"))
RESTART_BACKOFF_S: float = 5.0


async def run_supervisor(
    stages: List[Tuple[str, PipelineStage]],
    worker_count: int = DEFAULT_WORKER_COUNT,
    database_url: Optional[str] = None,
) -> None:
    """
    Launch worker_count concurrent workers sharing one connection pool.
    Runs indefinitely until cancelled.
    Scale-out: run another instance of this function pointed at the same DB.
    """
    pool = await make_pool(database_url)

    async def guarded_worker(worker_idx: int) -> None:
        while True:
            try:
                await run_worker(pool, stages)
            except asyncio.CancelledError:
                log.info("Worker %d cancelled cleanly.", worker_idx)
                raise
            except Exception:
                log.exception(
                    "Worker %d crashed — restarting in %.0fs", worker_idx, RESTART_BACKOFF_S
                )
                await asyncio.sleep(RESTART_BACKOFF_S)

    worker_tasks = [
        asyncio.create_task(guarded_worker(i), name=f"worker-{i}")
        for i in range(worker_count)
    ]
    log.info("Supervisor running %d workers.", worker_count)
    await asyncio.gather(*worker_tasks)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s — %(message)s",
    )
    # stages are injected at pipeline assembly time (Phase 2+)
    asyncio.run(run_supervisor(stages=[]))


if __name__ == "__main__":
    main()
