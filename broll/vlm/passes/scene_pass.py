"""Scene description pass — pure function, no I/O, no Postgres."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from broll.memory.schemas import ChunkNode
from broll.vlm.client import PassRequest

PASS_NAME = "scene_pass_v1"

_SCHEMA_PATH = Path(__file__).parent.parent / "schemas" / "scene_schema.json"


def build_request(keyframe_uris: List[str], chunk_node: ChunkNode) -> PassRequest:
    """
    Build a PassRequest for scene description.
    Pure function — no side effects.
    """
    schema = json.loads(_SCHEMA_PATH.read_text(encoding="utf-8"))

    image_content: List[Dict[str, Any]] = [
        {
            "type": "image_url",
            "image_url": {"url": uri},
        }
        for uri in keyframe_uris[:8]  # cap at 8 frames per pass
    ]
    messages = [
        {
            "role": "system",
            "content": (
                "You are a professional video analyst for Indian production houses. "
                "Analyse the provided keyframes and return a JSON object describing the scene."
            ),
        },
        {
            "role": "user",
            "content": [
                *image_content,
                {
                    "type": "text",
                    "text": (
                        "Analyse these keyframes. Return JSON with fields: "
                        "scene_type (INTERIOR/EXTERIOR/STUDIO/UNKNOWN), "
                        "location (string, max 200 chars), "
                        "time_of_day (DAY/NIGHT/GOLDEN_HOUR/BLUE_HOUR/OVERCAST/UNKNOWN), "
                        "description (string, max 500 chars), "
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
    """Normalise raw dict from VLM into canonical vlm_scene structure."""
    return {
        "scene_type": raw.get("scene_type", "UNKNOWN"),
        "location": raw.get("location", ""),
        "time_of_day": raw.get("time_of_day", "UNKNOWN"),
        "description": raw.get("description", ""),
        "confidence": float(raw.get("confidence", 0.0)),
        "pass_name": PASS_NAME,
    }
