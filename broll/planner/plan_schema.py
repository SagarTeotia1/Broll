"""TierConfig — Pydantic model for config/tiers.yaml."""
from __future__ import annotations
from pathlib import Path
import yaml
from pydantic import BaseModel, Field

CONFIG_PATH = Path(__file__).parent.parent / "config" / "tiers.yaml"


class PremiumConfig(BaseModel):
    min_technical_score: float = 0.80
    min_motion_diversity: float = 0.60
    max_lufs: float = -14.0


class StandardConfig(BaseModel):
    min_technical_score: float = 0.50


class ArchivalConfig(BaseModel):
    min_technical_score: float = 0.20


class TierConfig(BaseModel):
    reject_threshold: float = 0.20
    premium: PremiumConfig = Field(default_factory=PremiumConfig)
    standard: StandardConfig = Field(default_factory=StandardConfig)
    archival: ArchivalConfig = Field(default_factory=ArchivalConfig)


def load_tier_config(path: Path = CONFIG_PATH) -> TierConfig:
    """Load and validate tier config from YAML file."""
    with path.open(encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    return TierConfig.model_validate(data)


# ── Phase 7 models ────────────────────────────────────────────────────────────

from typing import List  # noqa: E402 — already imported via pydantic's namespace


class ShotBoundaryModel(BaseModel):
    """Pydantic version of ShotBoundary for serialization."""
    timestamp_s: float
    confidence: float


class ChunkPlan(BaseModel):
    """Plan for how a video segment maps to a chunk."""
    tc_in: float
    tc_out: float
    shot_boundaries: List[ShotBoundaryModel] = Field(default_factory=list)
    chunk_type: str = "UNKNOWN"
    is_montage: bool = False
