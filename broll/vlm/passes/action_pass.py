"""Action/activity detection pass — pure function, no I/O, no Postgres."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from broll.memory.schemas import ChunkNode
from broll.vlm.client import PassRequest

PASS_NAME = "action_pass_v1"

_SCHEMA_PATH = Path(__file__).parent.parent / "schemas" / "action_schema.json"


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
                "You are a professional video analyst. Identify human activities, "
                "actions, and events visible in the keyframes."
            ),
        },
        {
            "role": "user",
            "content": [
                *image_content,
                {
                    "type": "text",
                    "text": (
                        "Analyse these keyframes for action/activity. Return JSON with fields: "
                        "primary_action (string, main activity), "
                        "secondary_actions (list of strings), "
                        "subject_count (integer, number of visible people), "
                        "activity_intensity (LOW/MEDIUM/HIGH), "
                        "confidence (0.0-1.0)."
                    ),
                },
            ],
        },
    ]
    return PassRequest(
        pass_name=PASS_NAME,
        messages=messages,
        max_tokens=300,
        guided_json_dict=schema,
    )


def parse_result(raw: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "primary_action": raw.get("primary_action", ""),
        "secondary_actions": raw.get("secondary_actions", []),
        "subject_count": int(raw.get("subject_count", 0)),
        "activity_intensity": raw.get("activity_intensity", "MEDIUM"),
        "confidence": float(raw.get("confidence", 0.0)),
        "pass_name": PASS_NAME,
    }
