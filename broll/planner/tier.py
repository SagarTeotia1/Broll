"""
Deterministic tier planner — pure function, no I/O, no VLM calls.
Reads validated VLM output fields from ChunkNode and applies rule-based
tier assignment using TierConfig from config/tiers.yaml.

This replaces the VLM-based triage prompt deleted in Phase 5.
"""
from __future__ import annotations
from typing import Literal
from broll.memory.schemas import ChunkNode
from broll.planner.plan_schema import TierConfig

Tier = Literal["PREMIUM", "STANDARD", "ARCHIVAL", "REJECT"]


def _technical_score(chunk: ChunkNode) -> float:
    """Compute weighted technical quality score from vlm_technical dict."""
    tech = chunk.vlm_technical or {}
    sharpness = float(tech.get("sharpness", 0.0))
    exposure = float(tech.get("exposure", 0.0))
    noise_score = float(tech.get("noise_score", 0.0))
    return sharpness * 0.4 + exposure * 0.3 + noise_score * 0.3


def assign_tier(chunk: ChunkNode, config: TierConfig) -> Tier:
    """
    Pure deterministic function. No VLM calls. No I/O.
    Decision tree:
    1. technical_score < reject_threshold → REJECT
    2. technical >= premium.min AND motion_diversity >= premium.min AND lufs <= premium.max_lufs → PREMIUM
    3. technical >= standard.min → STANDARD
    4. else → ARCHIVAL
    """
    technical = _technical_score(chunk)

    if technical < config.reject_threshold:
        return "REJECT"

    motion = chunk.vlm_motion or {}
    motion_diversity = float(motion.get("diversity_score", 0.0))
    lufs = float(chunk.audio_lufs or -99.0)

    if (technical >= config.premium.min_technical_score
            and motion_diversity >= config.premium.min_motion_diversity
            and lufs <= config.premium.max_lufs):
        return "PREMIUM"

    if technical >= config.standard.min_technical_score:
        return "STANDARD"

    return "ARCHIVAL"


def assign_tier_batch(
    chunks: list[ChunkNode],
    config: TierConfig,
) -> list[Tier]:
    """Batch version — apply assign_tier to a list of chunks."""
    return [assign_tier(c, config) for c in chunks]
