"""
annotate_clip.py — Interactive annotation helper for the BRoll golden set.

Usage:
    python scripts/annotate_clip.py \\
        --clip-id clip_031 \\
        --proxy-uri "gs://broll-golden/clips/clip_031_proxy.mp4" \\
        --wav-uri "gs://broll-golden/clips/clip_031.wav" \\
        --duration 15.3 \\
        --language hi \\
        --chunk-type BROLL \\
        --tier PREMIUM
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import typer

app = typer.Typer(
    name="annotate-clip",
    help="Interactive annotation helper — writes JSON to eval/golden/annotations/ and updates manifest.json.",
    add_completion=False,
)

# ---------------------------------------------------------------------------
# Paths resolved relative to this script's location
# ---------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
ANNOTATIONS_DIR = REPO_ROOT / "eval" / "golden" / "annotations"
MANIFEST_PATH = REPO_ROOT / "eval" / "golden" / "manifest.json"

VALID_LANGUAGES = {"hi", "en", "hi-en", "ta", "te"}
VALID_CHUNK_TYPES = {"BROLL", "INTERVIEW", "MONTAGE", "AROLL", "TITLE_CARD", "UNKNOWN"}
VALID_TIERS = {"PREMIUM", "STANDARD", "ARCHIVAL", "REJECT"}
VALID_MOTION_LEVELS = {"low", "medium", "high"}
VALID_TECHNICAL_QUALITIES = {"sharp", "blurry", "noisy", "low_light"}


def _prompt(label: str, default: Optional[str] = None) -> str:
    """Prompt the user for a value, optionally showing a default."""
    value = typer.prompt(label, default=default or "", show_default=bool(default))
    return value.strip()


def _prompt_choice(label: str, choices: list[str]) -> str:
    """Prompt until the user enters a value from the allowed set."""
    choices_str = "/".join(choices)
    while True:
        value = typer.prompt(f"{label} ({choices_str})").strip().lower()
        # normalise: try exact match first, then case-insensitive
        if value in choices:
            return value
        upper = value.upper()
        if upper in choices:
            return upper
        typer.echo(f"  Invalid choice '{value}'. Must be one of: {choices_str}", err=True)


def _prompt_bool(label: str) -> bool:
    """Prompt for a yes/no answer, return bool."""
    while True:
        value = typer.prompt(f"{label} (y/n)").strip().lower()
        if value in ("y", "yes"):
            return True
        if value in ("n", "no"):
            return False
        typer.echo("  Please enter y or n.", err=True)


def _load_manifest() -> dict:
    if MANIFEST_PATH.exists():
        with MANIFEST_PATH.open(encoding="utf-8") as f:
            return json.load(f)
    # Minimal scaffold if manifest is missing
    return {
        "schema_version": "1.0.0",
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "description": "BRoll golden set — annotated clips for all phase gates",
        "note": "Video files are stored on GCS only, never in git.",
        "total_clips": 0,
        "coverage": {
            "BROLL": 0,
            "INTERVIEW": 0,
            "MONTAGE": 0,
            "AROLL": 0,
            "TITLE_CARD": 0,
            "UNKNOWN": 0,
            "edge_cases": 0,
        },
        "clips": [],
    }


def _save_manifest(manifest: dict) -> None:
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    with MANIFEST_PATH.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
        f.write("\n")


def _update_manifest(
    manifest: dict,
    clip_id: str,
    proxy_uri: str,
    wav_uri: str,
    chunk_type: str,
    tier: str,
    language: str,
    duration: float,
    is_edge_case: bool,
) -> dict:
    """Insert or update the clip entry in the manifest and recompute totals."""
    clips: list[dict] = manifest.get("clips", [])

    # Remove existing entry for this clip_id if present (idempotent re-annotation)
    existing_index = next((i for i, c in enumerate(clips) if c["clip_id"] == clip_id), None)

    entry: dict = {
        "clip_id": clip_id,
        "gcs_proxy_uri": proxy_uri,
        "gcs_wav_uri": wav_uri,
        "chunk_type": chunk_type,
        "tier": tier,
        "language": language,
        "duration_seconds": duration,
        "is_edge_case": is_edge_case,
        "annotation_file": f"annotations/{clip_id}.json",
    }

    if existing_index is not None:
        clips[existing_index] = entry
    else:
        clips.append(entry)

    # Sort clips by clip_id lexicographically for stable ordering
    clips.sort(key=lambda c: c["clip_id"])
    manifest["clips"] = clips

    # Recompute coverage counts from scratch
    coverage: dict[str, int] = {
        "BROLL": 0,
        "INTERVIEW": 0,
        "MONTAGE": 0,
        "AROLL": 0,
        "TITLE_CARD": 0,
        "UNKNOWN": 0,
        "edge_cases": 0,
    }
    for c in clips:
        ct = c.get("chunk_type", "UNKNOWN")
        if ct in coverage:
            coverage[ct] += 1
        else:
            coverage["UNKNOWN"] += 1
        if c.get("is_edge_case", False):
            coverage["edge_cases"] += 1

    manifest["coverage"] = coverage
    manifest["total_clips"] = len(clips)
    return manifest


@app.command()
def annotate(
    clip_id: str = typer.Option(..., "--clip-id", help="Clip identifier, e.g. clip_031"),
    proxy_uri: str = typer.Option(..., "--proxy-uri", help="GCS URI for proxy mp4"),
    wav_uri: str = typer.Option(..., "--wav-uri", help="GCS URI for wav file"),
    duration: float = typer.Option(..., "--duration", help="Duration in seconds"),
    language: str = typer.Option(..., "--language", help="Language code: hi|en|hi-en|ta|te"),
    chunk_type: str = typer.Option(..., "--chunk-type", help="Chunk type: BROLL|INTERVIEW|MONTAGE|AROLL|TITLE_CARD|UNKNOWN"),
    tier: str = typer.Option(..., "--tier", help="Tier: PREMIUM|STANDARD|ARCHIVAL|REJECT"),
    annotator: str = typer.Option("sagar1teotia@gmail.com", "--annotator", help="Annotator email"),
    annotation_version: str = typer.Option("1.0.0", "--annotation-version", help="Annotation schema version"),
    is_edge_case: bool = typer.Option(False, "--edge-case/--no-edge-case", help="Mark as edge case"),
) -> None:
    """Interactively collect ground-truth fields and write the annotation JSON."""

    # Validate enum args
    if language not in VALID_LANGUAGES:
        typer.echo(f"ERROR: language must be one of {VALID_LANGUAGES}", err=True)
        raise typer.Exit(1)
    if chunk_type not in VALID_CHUNK_TYPES:
        typer.echo(f"ERROR: chunk-type must be one of {VALID_CHUNK_TYPES}", err=True)
        raise typer.Exit(1)
    if tier not in VALID_TIERS:
        typer.echo(f"ERROR: tier must be one of {VALID_TIERS}", err=True)
        raise typer.Exit(1)

    typer.echo(f"\nAnnotating {clip_id}  ({chunk_type} / {tier} / {language} / {duration}s)\n")
    typer.echo("Answer each prompt. Press Enter to accept defaults where shown.\n")

    # --- Interactive prompts ---
    scene_description: str = typer.prompt("  scene_description").strip()

    has_speech: bool = _prompt_bool("  has_speech")

    transcript: Optional[str] = None
    if has_speech:
        raw_transcript = typer.prompt("  transcript (Enter=null if unavailable)", default="").strip()
        transcript = raw_transcript if raw_transcript else None

    face_count_raw = typer.prompt("  face_count", default="0").strip()
    try:
        face_count = int(face_count_raw)
    except ValueError:
        typer.echo("  Invalid integer for face_count, defaulting to 0.", err=True)
        face_count = 0

    motion_level: str = _prompt_choice("  motion_level", ["low", "medium", "high"])

    technical_quality: str = _prompt_choice(
        "  technical_quality", ["sharp", "blurry", "noisy", "low_light"]
    )

    audio_tags_raw = typer.prompt(
        "  audio_event_tags (comma-separated, Enter=none)", default=""
    ).strip()
    audio_event_tags: list[str] = (
        [t.strip() for t in audio_tags_raw.split(",") if t.strip()]
        if audio_tags_raw
        else []
    )

    # Build annotation document
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    annotation: dict = {
        "clip_id": clip_id,
        "gcs_proxy_uri": proxy_uri,
        "gcs_wav_uri": wav_uri,
        "duration_seconds": duration,
        "language": language,
        "ground_truth": {
            "chunk_type": chunk_type,
            "tier": tier,
            "tc_in": 0.0,
            "tc_out": duration,
            "scene_description": scene_description,
            "has_speech": has_speech,
            "transcript": transcript,
            "face_count": face_count,
            "motion_level": motion_level,
            "technical_quality": technical_quality,
            "audio_event_tags": audio_event_tags,
        },
        "annotator": annotator,
        "annotated_at": now_iso,
        "annotation_version": annotation_version,
    }

    if is_edge_case:
        annotation["is_edge_case"] = True
        edge_case_type = typer.prompt("  edge_case_type (short slug)").strip()
        edge_case_notes = typer.prompt("  edge_case_notes").strip()
        annotation["edge_case_type"] = edge_case_type
        annotation["edge_case_notes"] = edge_case_notes

    # Write annotation file
    ANNOTATIONS_DIR.mkdir(parents=True, exist_ok=True)
    annotation_path = ANNOTATIONS_DIR / f"{clip_id}.json"
    with annotation_path.open("w", encoding="utf-8") as f:
        json.dump(annotation, f, indent=2, ensure_ascii=False)
        f.write("\n")

    typer.echo(f"\n  Written: {annotation_path}")

    # Update manifest
    manifest = _load_manifest()
    manifest = _update_manifest(
        manifest=manifest,
        clip_id=clip_id,
        proxy_uri=proxy_uri,
        wav_uri=wav_uri,
        chunk_type=chunk_type,
        tier=tier,
        language=language,
        duration=duration,
        is_edge_case=is_edge_case,
    )
    _save_manifest(manifest)
    typer.echo(f"  Manifest updated: {MANIFEST_PATH}")
    typer.echo(f"  Total clips in manifest: {manifest['total_clips']}\n")


if __name__ == "__main__":
    app()
