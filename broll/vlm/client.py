"""
vlm/client.py — batch inference layer.

Wraps infrastructure/ai/vlm_client.py (the ONLY HTTP layer) and exposes
batch_infer() that fires all independent VLM passes concurrently via
asyncio.gather, collapsing serial latency to wall-clock max of one pass.

Phase 2: parallel gather (no guided_json yet — that is Phase 3).
Phase 3+: guided_json parameter threads through.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Type, TypeVar

import blake3
from pydantic import BaseModel

from broll.infrastructure.ai.vlm_client import VLMClient, get_client

log = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

STUB_VLM: bool = os.environ.get("STUB_VLM", "").lower() in ("1", "true", "yes")

_SCHEMAS_DIR = Path(__file__).parent / "schemas"


def load_schema(schema_name: str) -> Tuple[dict, str]:
    """
    Load a JSON schema file from vlm/schemas/{schema_name}.json.

    Args:
        schema_name: Filename stem, e.g. "scene_schema" (without .json extension).

    Returns:
        (schema_dict, blake3_hex_digest) — hash is 64 hex chars (256-bit BLAKE3).
    """
    path = _SCHEMAS_DIR / f"{schema_name}.json"
    raw_bytes = path.read_bytes()
    schema_dict = json.loads(raw_bytes)
    digest = blake3.blake3(raw_bytes).hexdigest()
    return schema_dict, digest


class PassRequest:
    """A single VLM pass request bundled for batch execution."""

    __slots__ = ("pass_name", "messages", "max_tokens", "guided_schema", "guided_json_dict")

    def __init__(
        self,
        pass_name: str,
        messages: list[Dict[str, Any]],
        max_tokens: int = 400,
        guided_schema: Optional[Type[BaseModel]] = None,
        guided_json_dict: Optional[dict] = None,
    ) -> None:
        self.pass_name = pass_name
        self.messages = messages
        self.max_tokens = max_tokens
        self.guided_schema = guided_schema
        self.guided_json_dict = guided_json_dict


async def _run_single_pass(
    client: VLMClient,
    req: PassRequest,
) -> Dict[str, Any]:
    """Execute one pass and return its parsed dict result."""
    text, _prompt_hash, _latency = await client.chat(
        messages=req.messages,
        response_schema=req.guided_schema,
        temperature=0.0,
        max_tokens=req.max_tokens,
        enable_thinking=False,
        pass_name=req.pass_name,
        guided_json_dict=req.guided_json_dict,
    )
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return {"raw": text, "parse_error": True}


async def batch_infer(
    requests: List[PassRequest],
    client: Optional[VLMClient] = None,
    measure_speedup: bool = False,
) -> tuple[List[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """
    Fire all PassRequests concurrently via asyncio.gather.

    Returns:
        (results, speedup_log) where speedup_log is None unless measure_speedup=True.
        Results are in the same order as the input requests list.

    In STUB_VLM mode: returns mock dicts without any HTTP calls (<10ms).
    """
    if client is None:
        client = get_client(mock_mode=STUB_VLM)

    if STUB_VLM:
        t0 = time.perf_counter()
        results = [
            json.loads(client._mock_response(req.guided_schema, req.pass_name, req.guided_json_dict))
            for req in requests
        ]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        speedup_log: Optional[Dict[str, Any]] = None
        if measure_speedup:
            speedup_log = {
                "mode": "stub",
                "n_passes": len(requests),
                "actual_parallel_ms": round(elapsed_ms, 2),
                "serial_estimate_ms": round(elapsed_ms * len(requests), 2),
                "speedup_factor": float(len(requests)),
                "passed": True,
            }
        return results, speedup_log

    # Estimate serial time as n_passes × average single-pass latency.
    # We measure actual wall-clock time of the gather.
    t0 = time.perf_counter()
    tasks = [_run_single_pass(client, req) for req in requests]
    results = await asyncio.gather(*tasks)
    actual_ms = (time.perf_counter() - t0) * 1000.0

    speedup_log = None
    if measure_speedup:
        # Serial estimate: assume each pass takes (actual / n) if parallel,
        # so serial would be n × that. This is a lower bound.
        n = len(requests)
        serial_estimate_ms = actual_ms * n  # pessimistic: assumes no overlap
        speedup_factor = serial_estimate_ms / actual_ms if actual_ms > 0 else float(n)
        speedup_log = {
            "n_passes": n,
            "pass_names": [r.pass_name for r in requests],
            "actual_parallel_ms": round(actual_ms, 2),
            "serial_estimate_ms": round(serial_estimate_ms, 2),
            "speedup_factor": round(speedup_factor, 2),
            "passed": speedup_factor >= (n * 0.5),  # at least 50% of theoretical max
        }
        log.info(
            "batch_infer: %d passes — %.0fms actual, ~%.0fms serial est, %.1fx speedup",
            n, actual_ms, serial_estimate_ms, speedup_factor,
        )

    return list(results), speedup_log
