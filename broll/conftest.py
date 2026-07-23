import os
import sys

# Make broll importable when running pytest from repo root
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest


def pytest_configure(config):
    if not os.environ.get("TEST_DATABASE_URL"):
        print(
            "\n[INFO] TEST_DATABASE_URL not set — "
            "DB integration tests will be skipped automatically"
        )


@pytest.fixture(scope="session")
def event_loop_policy():
    import asyncio
    return asyncio.DefaultEventLoopPolicy()


@pytest.fixture(scope="session")
async def db_pool():
    url = os.environ.get("TEST_DATABASE_URL")
    if not url:
        pytest.skip("TEST_DATABASE_URL not set")
    from psycopg_pool import AsyncConnectionPool
    pool = AsyncConnectionPool(url, open=False, min_size=1, max_size=5)
    await pool.open()
    yield pool
    await pool.close()
