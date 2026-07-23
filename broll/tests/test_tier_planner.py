"""Phase 5 gate tests — deterministic tier planner."""
from hypothesis import given, strategies as st, settings

from broll.memory.schemas import ChunkNode, ProvenanceBlock
from broll.planner.plan_schema import TierConfig, load_tier_config
from broll.planner.tier import assign_tier


DEFAULT_CONFIG = TierConfig()


def make_chunk(sharpness=0.8, exposure=0.8, noise=0.8, diversity=0.7, lufs=-16.0):
    """Helper to build a ChunkNode with specific technical values."""
    return ChunkNode(
        chunk_id="test",
        project_id="p",
        client_id="c",
        tc_in=0.0,
        tc_out=10.0,
        vlm_technical={"sharpness": sharpness, "exposure": exposure, "noise_score": noise,
                       "overall_quality": 0.8, "broadcast_safe": True, "colour_grading": "NATURAL",
                       "artifacts": [], "confidence": 0.9},
        vlm_motion={"diversity_score": diversity, "motion_energy": 0.5, "camera_movement": "STATIC",
                    "shot_type": "MEDIUM", "composition_quality": 0.8, "confidence": 0.9},
        audio_lufs=lufs,
        provenance=ProvenanceBlock.stub("test"),
    )


def test_reject_when_technical_score_below_threshold():
    chunk = make_chunk(sharpness=0.0, exposure=0.1, noise=0.1)  # score = 0.07 < 0.20
    assert assign_tier(chunk, DEFAULT_CONFIG) == "REJECT"


def test_premium_when_all_conditions_met():
    chunk = make_chunk(sharpness=0.95, exposure=0.90, noise=0.90, diversity=0.75, lufs=-18.0)
    assert assign_tier(chunk, DEFAULT_CONFIG) == "PREMIUM"


def test_standard_when_decent_technical_but_low_motion():
    chunk = make_chunk(sharpness=0.7, exposure=0.7, noise=0.7, diversity=0.1, lufs=-12.0)
    # technical_score ≈ 0.70 >= 0.50 (standard) but diversity=0.1 < 0.60 (premium)
    assert assign_tier(chunk, DEFAULT_CONFIG) == "STANDARD"


def test_archival_when_low_technical_above_reject():
    chunk = make_chunk(sharpness=0.3, exposure=0.3, noise=0.3)  # score ≈ 0.30, between 0.20 and 0.50
    assert assign_tier(chunk, DEFAULT_CONFIG) == "ARCHIVAL"


def test_tier_planner_is_pure():
    """Same input always produces same output (deterministic)."""
    chunk = make_chunk()
    results = {assign_tier(chunk, DEFAULT_CONFIG) for _ in range(100)}
    assert len(results) == 1  # always same tier


def test_no_vlm_technical_defaults_to_reject():
    """Missing vlm_technical → all scores 0 → REJECT."""
    chunk = ChunkNode(
        chunk_id="t", project_id="p", client_id="c",
        tc_in=0.0, tc_out=5.0, provenance=ProvenanceBlock.stub("test"),
    )
    assert assign_tier(chunk, DEFAULT_CONFIG) == "REJECT"


def test_load_tier_config_from_yaml():
    """config/tiers.yaml must load into TierConfig without errors."""
    config = load_tier_config()
    assert config.reject_threshold == 0.20
    assert config.premium.min_technical_score == 0.80


@given(
    sharpness=st.floats(min_value=0.0, max_value=1.0),
    exposure=st.floats(min_value=0.0, max_value=1.0),
    noise=st.floats(min_value=0.0, max_value=1.0),
)
@settings(max_examples=200)
def test_hypothesis_reject_property(sharpness, exposure, noise):
    """Property: if technical_score < 0.20, result is always REJECT."""
    chunk = make_chunk(sharpness=sharpness, exposure=exposure, noise=noise, diversity=0.9, lufs=-20.0)
    tech_score = sharpness * 0.4 + exposure * 0.3 + noise * 0.3
    result = assign_tier(chunk, DEFAULT_CONFIG)
    if tech_score < 0.20:
        assert result == "REJECT", f"Expected REJECT for score {tech_score:.3f}, got {result}"


@given(
    sharpness=st.floats(min_value=0.8, max_value=1.0),
    exposure=st.floats(min_value=0.8, max_value=1.0),
    noise=st.floats(min_value=0.8, max_value=1.0),
    diversity=st.floats(min_value=0.6, max_value=1.0),
    lufs=st.floats(min_value=-40.0, max_value=-14.0),
)
@settings(max_examples=200)
def test_hypothesis_premium_property(sharpness, exposure, noise, diversity, lufs):
    """Property: if all premium conditions met, result is always PREMIUM."""
    chunk = make_chunk(sharpness=sharpness, exposure=exposure, noise=noise, diversity=diversity, lufs=lufs)
    result = assign_tier(chunk, DEFAULT_CONFIG)
    assert result == "PREMIUM", f"Expected PREMIUM but got {result}"
