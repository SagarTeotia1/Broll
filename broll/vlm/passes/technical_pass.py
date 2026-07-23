"""Technical quality assessment pass — pure function, no I/O, no Postgres."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from broll.memory.schemas import ChunkNode
from broll.vlm.client import PassRequest

PASS_NAME = "technical_pass_v1"

_SCHEMA_PATH = Path(__file__).parent.parent / "schemas" / "technical_schema.json"


def build_request(keyframe_uris: List[str], chunk_node: ChunkNode) -> PassRequest:
    schema = json.loads(_SCHEMA_PATH.read_text(encoding="utf-8"))

    image_content: List[Dict[str, Any]] = [
        {"type": "image_url", "image_url": {"url": uri}}
        for uri in keyframe_uris[:8]
    ]
    messages = [
        {
            "role": "system",
            "content": (
                "You are a video quality control expert for broadcast production. "
                "Assess technical quality of the provided keyframes objectively."
            ),
        },
        {
            "role": "user",
            "content": [
                *image_content,
                {
                    "type": "text",
                    "text": (
                        "Assess technical quality of these frames. Return JSON with fields: "
                        "sharpness (0.0-1.0), "
                        "exposure (0.0-1.0, 0=severe over/under, 1=perfect), "
                        "noise_score (0.0-1.0, 1=clean, 0=very noisy), "
                        "colour_grading (FLAT/NATURAL/STYLISED/LOG/UNKNOWN), "
                        "artifacts (list of strings, e.g. ['motion_blur','grain']), "
                        "overall_quality (0.0-1.0), "
                        "broadcast_safe (true/false), "
                        "confidence (0.0-1.0)."
                    ),
                },
            ],
        },
    ]
    return PassRequest(
        pass_name=PASS_NAME,
        messages=messages,
        max_tokens=400,
        guided_json_dict=schema,
    )


def parse_result(raw: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "sharpness": float(raw.get("sharpness", 0.5)),
        "exposure": float(raw.get("exposure", 0.5)),
        "noise_score": float(raw.get("noise_score", 0.5)),
        "colour_grading": raw.get("colour_grading", "UNKNOWN"),
        "artifacts": raw.get("artifacts", []),
        "overall_quality": float(raw.get("overall_quality", 0.5)),
        "broadcast_safe": bool(raw.get("broadcast_safe", True)),
        "confidence": float(raw.get("confidence", 0.0)),
        "pass_name": PASS_NAME,
    }
