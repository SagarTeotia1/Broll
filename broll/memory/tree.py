"""Node tree traversal helpers — scene/sequence rollups, MONTAGE member lookup."""

from __future__ import annotations

import logging
from typing import Any, Dict, List

from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

log = logging.getLogger(__name__)


async def get_chunks_in_range(
    pool: AsyncConnectionPool,
    project_id: str,
    tc_in: float,
    tc_out: float,
) -> List[Dict[str, Any]]:
    """Return all chunks whose time range falls within [tc_in, tc_out]."""
    async with pool.connection() as conn:
        async with conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(
                """
                SELECT * FROM chunk_nodes
                WHERE project_id = %s
                  AND tc_in >= %s
                  AND tc_out <= %s
                ORDER BY tc_in ASC
                """,
                (project_id, tc_in, tc_out),
            )
            return [dict(r) for r in await cur.fetchall()]


async def get_montage_members(
    pool: AsyncConnectionPool,
    project_id: str,
    montage_chunk_id: str,
) -> List[Dict[str, Any]]:
    """
    Return member shots of a MONTAGE chunk.
    Member IDs are stored in vlm_analysis->'montage_members'.
    """
    async with pool.connection() as conn:
        async with conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(
                """
                SELECT cn.*
                FROM chunk_nodes cn
                WHERE cn.project_id = %s
                  AND cn.chunk_id = ANY(
                      SELECT jsonb_array_elements_text(
                          c.vlm_analysis -> 'montage_members'
                      )
                      FROM chunk_nodes c
                      WHERE c.chunk_id = %s
                  )
                ORDER BY cn.tc_in ASC
                """,
                (project_id, montage_chunk_id),
            )
            return [dict(r) for r in await cur.fetchall()]


async def get_adjacent_chunks(
    pool: AsyncConnectionPool,
    project_id: str,
    tc_in: float,
    window_s: float = 30.0,
) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Return (prev_chunks, next_chunks) within window_s of tc_in.
    Used by Pass 2 continuity stitch.
    """
    async with pool.connection() as conn:
        async with conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(
                """
                SELECT * FROM chunk_nodes
                WHERE project_id = %s AND tc_out <= %s AND tc_out >= %s
                ORDER BY tc_out DESC LIMIT 3
                """,
                (project_id, tc_in, tc_in - window_s),
            )
            prev = [dict(r) for r in await cur.fetchall()]

            await cur.execute(
                """
                SELECT * FROM chunk_nodes
                WHERE project_id = %s AND tc_in >= %s AND tc_in <= %s
                ORDER BY tc_in ASC LIMIT 3
                """,
                (project_id, tc_in, tc_in + window_s),
            )
            nxt = [dict(r) for r in await cur.fetchall()]
            return prev, nxt
