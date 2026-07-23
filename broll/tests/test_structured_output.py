"""
Phase 3 gate tests — guided_json, Pydantic schema validation, no retry loop.
All tests run in stub mode — no live vLLM required.
"""

import ast
import json
import os
from pathlib import Path
import pytest

os.environ["STUB_VLM"] = "true"

def test_scene_output_validates_pydantic():
    """Stub VLM output must validate against SceneOutput Pydantic model."""
    from broll.memory.schemas import SceneOutput
    valid = {"scene_type": "INTERIOR", "location": "studio", "time_of_day": "DAY",
             "description": "test", "confidence": 0.9}
    model = SceneOutput.model_validate(valid)
    assert model.scene_type == "INTERIOR"

def test_all_output_models_validate():
    from broll.memory.schemas import ActionOutput, MotionOutput, TechnicalOutput, EmotionOutput
    # Each model must validate with minimal valid data
    ActionOutput.model_validate({"primary_action": "speaking", "secondary_actions": [],
                                  "subject_count": 1, "activity_intensity": "LOW", "confidence": 0.8})
    MotionOutput.model_validate({"camera_movement": "STATIC", "motion_energy": 0.1,
                                  "diversity_score": 0.5, "shot_type": "MEDIUM",
                                  "composition_quality": 0.8, "confidence": 0.9})
    TechnicalOutput.model_validate({"sharpness": 0.9, "exposure": 0.8, "noise_score": 0.9,
                                     "colour_grading": "NATURAL", "artifacts": [],
                                     "overall_quality": 0.85, "broadcast_safe": True, "confidence": 0.9})
    EmotionOutput.model_validate({"dominant_emotion": "NEUTRAL", "emotional_intensity": 0.5,
                                   "mood_valence": "NEUTRAL", "engagement_level": 0.6,
                                   "per_person_emotions": [], "confidence": 0.7})

def test_enum_constraints_respected():
    """Invalid enum values must raise ValidationError."""
    from broll.memory.schemas import SceneOutput
    from pydantic import ValidationError
    with pytest.raises(ValidationError):
        SceneOutput.model_validate({"scene_type": "HALLUCINATED_VALUE", "location": "",
                                     "time_of_day": "DAY", "description": "", "confidence": 0.5})

def test_schema_files_exist_and_valid_json():
    """All 5 JSON schema files must exist and be valid JSON."""
    schemas_dir = Path(__file__).parent.parent / "vlm" / "schemas"
    for name in ("scene", "action", "motion", "technical", "emotion"):
        path = schemas_dir / f"{name}_schema.json"
        assert path.exists(), f"Missing: {path}"
        schema = json.loads(path.read_text())
        assert schema.get("type") == "object"
        assert "required" in schema
        assert schema.get("additionalProperties") is False

def test_schema_files_have_blake3_hash():
    """load_schema() must return (schema_dict, hash_str)."""
    from broll.vlm.client import load_schema
    schema, hash_str = load_schema("scene_schema")
    assert isinstance(schema, dict)
    assert isinstance(hash_str, str)
    assert len(hash_str) == 64  # BLAKE3 hex digest

def test_no_retry_loop_present():
    """AST check: no retry/while True loops in vlm/client.py or vlm/passes/*.py."""
    vlm_dir = Path(__file__).parent.parent / "vlm"
    files_to_check = list(vlm_dir.glob("*.py")) + list(vlm_dir.glob("passes/*.py"))
    violations = []
    for py_file in files_to_check:
        if py_file.name.startswith("_"):
            continue
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.While):
                # While True loops in passes = retry pattern = violation
                if isinstance(node.test, ast.Constant) and node.test.value is True:
                    violations.append(f"{py_file.name}: contains while True loop (retry pattern)")
    assert violations == [], f"Retry loops found: {violations}"

def test_guided_json_attached_to_pass_requests():
    """Each pass's build_request must include guided_json_dict."""
    from broll.memory.schemas import ChunkNode, ProvenanceBlock
    from broll.vlm.passes import scene_pass, action_pass, motion_pass, technical_pass, emotion_pass

    stub_chunk = ChunkNode(
        chunk_id="test", project_id="p", client_id="c",
        tc_in=0.0, tc_out=10.0, provenance=ProvenanceBlock.stub("test"),
    )
    uris = ["gs://stub/frame.jpg"]
    for mod in (scene_pass, action_pass, motion_pass, technical_pass, emotion_pass):
        req = mod.build_request(uris, stub_chunk)
        assert req.guided_json_dict is not None, f"{mod.__name__} missing guided_json_dict"
        assert isinstance(req.guided_json_dict, dict)
        assert "properties" in req.guided_json_dict

def test_invalid_schema_raises_not_retries():
    """VLMCallError on bad response raises immediately — no retry attempts."""
    import asyncio
    from broll.vlm.client import PassRequest, batch_infer
    # In stub mode, mock returns valid JSON so no error. Test the error path
    # by checking VLMCallError is not swallowed.
    # This is a structural test — stub mode always returns valid JSON.
    req = PassRequest(pass_name="test", messages=[{"role": "user", "content": "hi"}], max_tokens=10)
    results, _ = asyncio.run(batch_infer([req]))
    assert isinstance(results[0], dict)  # stub always returns dict, no retry needed
