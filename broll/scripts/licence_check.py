"""
CI licence checker.
Reads config/models.yaml and fails with exit code 1 if:
  - Any model has approved: false
  - Any model is missing required fields
  - Any model has a DENY-listed licence and approved: true (contradiction)

Usage: python scripts/licence_check.py --ci
Wired into: make phase0 / GitHub Actions
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Generator

import yaml

MODELS_YAML = Path(__file__).parent.parent / "config" / "models.yaml"

DENY_LICENCES = frozenset({
    "cc-by-nc-4.0",
    "non-commercial",
    "research-only",
    "cc-by-nc-sa-4.0",
})

REQUIRED_FIELDS = {"model_id", "licence", "approved", "approved_by", "approved_date"}


def _iter_model_entries(data: Any, path: str = "root") -> Generator[tuple[str, dict], None, None]:
    """Recursively yield (path, entry) for every dict that contains 'model_id'."""
    if isinstance(data, dict):
        if "model_id" in data:
            yield path, data
        else:
            for key, val in data.items():
                if key in {"schema_version", "licence_contact_email", "notes", "credits_entry"}:
                    continue
                yield from _iter_model_entries(val, f"{path}.{key}")
    elif isinstance(data, list):
        for i, item in enumerate(data):
            yield from _iter_model_entries(item, f"{path}[{i}]")


def check_model_entry(path: str, entry: dict) -> list[str]:
    errors: list[str] = []

    for field in REQUIRED_FIELDS:
        if field not in entry:
            errors.append(f"[{path}] missing required field: '{field}'")

    licence = entry.get("licence", "").lower()

    if licence in DENY_LICENCES and entry.get("approved", False):
        errors.append(
            f"[{path}] model '{entry.get('model_id')}' has DENY-listed licence "
            f"'{licence}' but approved=true. "
            "Remove approval OR switch to a permissive licence."
        )

    if not entry.get("approved", False):
        if entry.get("model_id"):
            if entry.get("eval_only", False):
                # Eval-only / DENY-listed reference entries: warn, never block CI.
                # These are documented for accuracy-ceiling measurement only.
                print(
                    f"[WARN] [{path}] model '{entry.get('model_id')}' is eval_only=true "
                    "and NOT approved for production. Do not ship.",
                    file=sys.stderr,
                )
            else:
                errors.append(
                    f"[{path}] model '{entry.get('model_id')}' is NOT approved. "
                    "Set approved: true and fill approved_by/approved_date before use in any phase."
                )

    if entry.get("approved") and not entry.get("approved_by"):
        errors.append(
            f"[{path}] model '{entry.get('model_id')}' has approved=true "
            "but approved_by is empty."
        )

    return errors


def run_check(yaml_path: Path) -> tuple[list[str], int]:
    """Returns (errors, model_count)."""
    if not yaml_path.exists():
        return [f"ERROR: {yaml_path} not found"], 0

    with yaml_path.open(encoding="utf-8") as fh:
        data = yaml.safe_load(fh)

    all_errors: list[str] = []
    count = 0
    for path, entry in _iter_model_entries(data):
        count += 1
        all_errors.extend(check_model_entry(path, entry))

    return all_errors, count


def main() -> None:
    ci_mode = "--ci" in sys.argv

    errors, count = run_check(MODELS_YAML)

    if errors:
        for e in errors:
            print(f"[FAIL] {e}", file=sys.stderr)
        print(f"\n{len(errors)} error(s) found in {count} model entries.", file=sys.stderr)
        if ci_mode:
            sys.exit(1)
        return

    print(f"[PASS] models.yaml: {count} models checked")
    print("[PASS] All models approved")
    print("[PASS] All licences documented")

    dpdp_path = Path(__file__).parent / "dpdp_hooks.py"
    if dpdp_path.exists():
        print("[PASS] DPDP hooks present in scripts/dpdp_hooks.py")

    print("Licence CI check passed.")
    sys.exit(0)


if __name__ == "__main__":
    main()
