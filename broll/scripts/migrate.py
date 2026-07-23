"""
Run all SQL migrations in memory/migrations/ in lexicographic order.
Usage: python scripts/migrate.py
Or:    make migrate
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

import psycopg
from dotenv import load_dotenv

load_dotenv()

log = logging.getLogger(__name__)
MIGRATIONS_DIR = Path(__file__).parent.parent / "memory" / "migrations"


def run_migrations(database_url: str) -> None:
    migration_files = sorted(MIGRATIONS_DIR.glob("*.sql"))
    if not migration_files:
        log.warning("No migration files found in %s", MIGRATIONS_DIR)
        return

    # psycopg3 expects postgresql:// not postgresql+psycopg://
    conninfo = database_url.replace("postgresql+psycopg://", "postgresql://")

    with psycopg.connect(conninfo, autocommit=True) as conn:
        for mf in migration_files:
            sql = mf.read_text(encoding="utf-8")
            log.info("Applying %s …", mf.name)
            conn.execute(sql)
            log.info("  OK")

    print(f"\n{len(migration_files)} migration(s) applied successfully.")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    db_url = os.environ.get("DATABASE_URL")
    if not db_url:
        print("ERROR: DATABASE_URL not set in environment or .env", file=sys.stderr)
        sys.exit(1)
    run_migrations(db_url)


if __name__ == "__main__":
    main()
