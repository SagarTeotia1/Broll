"""Keyframe extraction from proxy MP4 and R2 upload."""
from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path

from broll.infrastructure.storage import upload_file


def extract_keyframes(
    proxy_path: str,
    output_dir: str,
    fps: float = 1.0,
    quality: int = 90,
) -> list[str]:
    """
    Extract frames at fps rate. Returns sorted list of local JPEG paths.
    quality maps to ffmpeg -q:v (2=best, 31=worst). 90% JPEG ≈ q:v 2.
    """
    output_dir = str(output_dir)
    os.makedirs(output_dir, exist_ok=True)
    pattern = os.path.join(output_dir, "frame_%04d.jpg")
    cmd = [
        "ffmpeg", "-i", proxy_path,
        "-vf", f"fps={fps}",
        "-q:v", "2",
        "-y", pattern,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg keyframe extraction failed: {result.stderr[-500:]}")
    return list(
        str(p) for p in sorted(Path(output_dir).glob("frame_*.jpg"), key=lambda p: p.name)
    )


def upload_keyframes(
    local_paths: list[str],
    client_id: str,
    project_id: str,
    chunk_id: str,
    bucket: str | None = None,
) -> list[str]:
    """Upload keyframe JPEGs to R2. Returns list of r2:// URIs."""
    uris = []
    for local_path in local_paths:
        frame_name = Path(local_path).name
        key = f"keyframes/{client_id}/{project_id}/{chunk_id}/{frame_name}"
        uri = upload_file(local_path, key, bucket=bucket, content_type="image/jpeg")
        uris.append(uri)
    return uris


def extract_and_upload(
    proxy_path: str,
    client_id: str,
    project_id: str,
    chunk_id: str,
    bucket: str | None = None,
    duration: float = 0.0,
) -> list[str]:
    """Full pipeline: extract → upload → clean up. Returns r2:// URIs."""
    fps = 1.0 if duration < 30.0 else 0.5

    with tempfile.TemporaryDirectory(prefix="broll_keyframes_") as tmp_dir:
        local_paths = extract_keyframes(proxy_path, tmp_dir, fps=fps)
        uris = upload_keyframes(local_paths, client_id, project_id, chunk_id, bucket=bucket)

    return uris


def stub_keyframes(chunk_id: str, n: int = 3) -> list[str]:
    """Return fake r2:// URIs for testing without storage. Used when STUB_STORAGE=true."""
    return [
        f"r2://broll-stub/keyframes/stub_client/stub_project/{chunk_id}/frame_{i:04d}.jpg"
        for i in range(n)
    ]
