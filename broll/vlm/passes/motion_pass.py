"""Camera motion analysis pass — pure function, no I/O, no Postgres."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from broll.memory.schemas import ChunkNode
from broll.vlm.client import PassRequest

PASS_NAME = "motion_pass_v1"

_SCHEMA_PATH = Path(__file__).parent.parent / "schemas" / "motion_schema.json"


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
                "You are a cinematography expert. Analyse camera motion and composition "
                "across the provided keyframes."
            ),
        },
        {
            "role": "user",
            "content": [
                *image_content,
                {
                    "type": "text",
                    "text": (
                        "Analyse camera motion and composition. Return JSON with fields: "
                        "camera_movement (STATIC/PAN/TILT/ZOOM/DOLLY/HANDHELD/CRANE/UNKNOWN), "
                        "motion_energy (0.0-1.0, 0=completely static), "
                        "diversity_score (0.0-1.0, visual variety across frames), "
                        "shot_type (WIDE/MEDIUM/CLOSE_UP/EXTREME_CLOSE_UP/AERIAL/UNKNOWN), "
                        "composition_quality (0.0-1.0), "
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
        "camera_movement": raw.get("camera_movement", "UNKNOWN"),
        "motion_energy": float(raw.get("motion_energy", 0.0)),
        "diversity_score": float(raw.get("diversity_score", 0.0)),
        "shot_type": raw.get("shot_type", "UNKNOWN"),
        "composition_quality": float(raw.get("composition_quality", 0.0)),
        "confidence": float(raw.get("confidence", 0.0)),
        "pass_name": PASS_NAME,
    }
