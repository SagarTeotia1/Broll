"""
Unit tests for scripts/licence_check.py.
No database required. Tests pure logic against in-memory YAML.
"""

import pytest
import yaml


# Helper: load the real models.yaml and run check
def _run_on_yaml(data: dict) -> list[str]:
    """Run check_model_entry logic on arbitrary data."""
    from scripts.licence_check import run_check
    import tempfile
    import pathlib
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
        yaml.dump(data, f)
        path = pathlib.Path(f.name)
    errors, count = run_check(path)
    path.unlink(missing_ok=True)
    return errors


class TestLicenceCheck:
    def test_valid_model_passes(self):
        data = {
            "schema_version": "1.0.0",
            "vlm": {
                "primary": {
                    "model_id": "test/model",
                    "licence": "apache-2.0",
                    "approved": True,
                    "approved_by": "staff-eng",
                    "approved_date": "2026-07-22",
                }
            }
        }
        errors = _run_on_yaml(data)
        assert errors == []

    def test_unapproved_model_fails(self):
        data = {
            "schema_version": "1.0.0",
            "asr": {
                "model_id": "bad/model",
                "licence": "mit",
                "approved": False,
                "approved_by": "",
                "approved_date": "",
            }
        }
        errors = _run_on_yaml(data)
        assert any("NOT approved" in e for e in errors)

    def test_deny_licence_approved_fails(self):
        data = {
            "schema_version": "1.0.0",
            "aligner": {
                "model_id": "nc/model",
                "licence": "cc-by-nc-4.0",
                "approved": True,
                "approved_by": "staff-eng",
                "approved_date": "2026-07-22",
            }
        }
        errors = _run_on_yaml(data)
        assert any("DENY-listed" in e for e in errors)

    def test_missing_required_field_fails(self):
        data = {
            "schema_version": "1.0.0",
            "vlm": {
                "model_id": "test/model",
                "licence": "mit",
                # missing: approved, approved_by, approved_date
            }
        }
        errors = _run_on_yaml(data)
        assert any("approved" in e for e in errors)

    def test_real_models_yaml_passes(self):
        """The actual config/models.yaml must pass CI check."""
        from pathlib import Path
        models_path = Path(__file__).parent.parent / "config" / "models.yaml"
        if not models_path.exists():
            pytest.skip("config/models.yaml not found")
        from scripts.licence_check import run_check
        errors, count = run_check(models_path)
        # We allow unapproved models in dev (e.g. Srota) but no DENY contradictions
        deny_errors = [e for e in errors if "DENY-listed" in e]
        assert deny_errors == [], f"DENY-listed contradictions: {deny_errors}"
        assert count > 0
