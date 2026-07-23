"""
Emotion/affect analysis pass — sequential (depends on face_ids from face pass).
Pure function, no I/O, no Postgres.

This pass runs AFTER face detection because it focuses on detected faces.
It is NOT included in the parallel asyncio.gather group.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from broll.memory.schemas import ChunkNode
from broll.vlm.client import PassRequest

PASS_NAME = "emotion_pass_v1"

_SCHEMA_PATH = Path(__file__).parent.parent / "schemas" / "emotion_schema.json"


def build_request(
    keyframe_uris: List[str],
    chunk_node: ChunkNode,
) -> PassRequest:
    """
    Build emotion pass request. Uses face_ids from chunk_node to focus analysis.
    Runs sequentially after face pass — not in parallel gather.
    """
    schema = json.loads(_SCHEMA_PATH.read_text(encoding="utf-8"))

    face_context = ""
    if chunk_node.face_ids:
        face_context = f" {len(chunk_node.face_ids)} distinct face(s) detected."

    image_content: List[Dict[str, Any]] = [
        {"type": "image_url", "image_url": {"url": uri}}
        for uri in keyframe_uris[:8]
    ]
    messages = [
        {
            "role": "system",
            "content": (
                "You are a skilled video editor assessing emotional tone and affect. "
                "Focus on visible facial expressions, body language, and mood."
            ),
        },
        {
            "role": "user",
            "content": [
                *image_content,
                {
                    "type": "text",
                    "text": (
                        f"Analyse emotional content of these frames.{face_context} "
                        "Return JSON with fields: "
                        "dominant_emotion (HAPPY/SAD/NEUTRAL/EXCITED/TENSE/SURPRISED/ANGRY/UNKNOWN), "
                        "emotional_intensity (0.0-1.0), "
                        "mood_valence (POSITIVE/NEGATIVE/NEUTRAL), "
                        "engagement_level (0.0-1.0), "
                        "per_person_emotions (list of {person_idx, emotion, confidence}), "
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
        "dominant_emotion": raw.get("dominant_emotion", "UNKNOWN"),
        "emotional_intensity": float(raw.get("emotional_intensity", 0.0)),
        "mood_valence": raw.get("mood_valence", "NEUTRAL"),
        "engagement_level": float(raw.get("engagement_level", 0.0)),
        "per_person_emotions": raw.get("per_person_emotions", []),
        "confidence": float(raw.get("confidence", 0.0)),
        "pass_name": PASS_NAME,
    }
