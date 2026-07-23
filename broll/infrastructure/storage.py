"""
infrastructure/storage.py — unified object storage client.

Wraps Cloudflare R2 (S3-compatible) via boto3.
All other modules import upload_file() / download_file() / public_uri() from here.
No raw boto3 / GCS SDK calls anywhere else in the codebase.

Environment variables required:
    CLOUDFLARE_ACCOUNT_ID  — Cloudflare account ID (hex string)
    R2_ACCESS_KEY_ID       — R2 API token access key
    R2_SECRET_ACCESS_KEY   — R2 API token secret
    R2_BUCKET_NAME         — default bucket name
    R2_ENDPOINT            — https://<account_id>.r2.cloudflarestorage.com
    R2_PUBLIC_URL          — optional public URL prefix (e.g. https://cdn.example.com)
                             if not set, URIs are r2://<bucket>/<key>
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Optional
import io

log = logging.getLogger(__name__)

# Stub flag only — read at import time (must be set before import)
_STUB = os.environ.get("STUB_STORAGE", "").lower() in ("1", "true", "yes")

_client = None  # lazy-initialised


def _cfg() -> dict:
    """Read R2 config lazily so dotenv has time to load before first call."""
    account_id = os.environ.get("CLOUDFLARE_ACCOUNT_ID", "")
    endpoint = os.environ.get(
        "R2_ENDPOINT",
        f"https://{account_id}.r2.cloudflarestorage.com" if account_id else "",
    )
    return {
        "access_key": os.environ.get("R2_ACCESS_KEY_ID", ""),
        "secret_key": os.environ.get("R2_SECRET_ACCESS_KEY", ""),
        "bucket":     os.environ.get("R2_BUCKET_NAME", "broll-pipeline"),
        "public_url": os.environ.get("R2_PUBLIC_URL", "").rstrip("/"),
        "endpoint":   endpoint,
    }


def _get_client():
    global _client
    if _client is None:
        import boto3  # type: ignore
        cfg = _cfg()
        _client = boto3.client(
            "s3",
            endpoint_url=cfg["endpoint"],
            aws_access_key_id=cfg["access_key"],
            aws_secret_access_key=cfg["secret_key"],
            region_name="auto",
        )
    return _client


def _default_bucket() -> str:
    return os.environ.get("R2_BUCKET_NAME", "broll-pipeline")


def _public_url_prefix() -> str:
    return os.environ.get("R2_PUBLIC_URL", "").rstrip("/")


# ── Public API ────────────────────────────────────────────────────────────────

def upload_file(
    local_path: str,
    key: str,
    bucket: Optional[str] = None,
    content_type: str = "application/octet-stream",
) -> str:
    """
    Upload a local file to R2.

    Returns the canonical URI: r2://<bucket>/<key>
    (or public HTTPS URL if R2_PUBLIC_URL is set).
    """
    bucket = bucket or _default_bucket()

    if _STUB:
        uri = _make_uri(bucket, key)
        log.debug("STUB upload: %s -> %s", local_path, uri)
        return uri

    _get_client().upload_file(
        Filename=local_path,
        Bucket=bucket,
        Key=key,
        ExtraArgs={"ContentType": content_type},
    )
    uri = _make_uri(bucket, key)
    log.info("Uploaded %s -> %s", local_path, uri)
    return uri


def upload_bytes(
    data: bytes,
    key: str,
    bucket: Optional[str] = None,
    content_type: str = "application/octet-stream",
) -> str:
    """Upload raw bytes to R2. Returns canonical URI."""
    bucket = bucket or _default_bucket()

    if _STUB:
        return _make_uri(bucket, key)

    _get_client().upload_fileobj(
        io.BytesIO(data),
        Bucket=bucket,
        Key=key,
        ExtraArgs={"ContentType": content_type},
    )
    return _make_uri(bucket, key)


def download_file(uri: str, local_path: str) -> None:
    """
    Download an R2 object to a local path.

    Accepts r2://<bucket>/<key> or https://<public>/<key>.
    """
    if _STUB:
        log.debug("STUB download: %s -> %s", uri, local_path)
        return

    bucket, key = _parse_uri(uri)
    Path(local_path).parent.mkdir(parents=True, exist_ok=True)
    _get_client().download_file(Bucket=bucket, Key=key, Filename=local_path)
    log.info("Downloaded %s -> %s", uri, local_path)


def download_bytes(uri: str) -> bytes:
    """Download an R2 object and return raw bytes."""
    if _STUB:
        return b""

    bucket, key = _parse_uri(uri)
    buf = io.BytesIO()
    _get_client().download_fileobj(Bucket=bucket, Key=key, Fileobj=buf)
    return buf.getvalue()


def object_exists(uri: str) -> bool:
    """Return True if the R2 object exists."""
    if _STUB:
        return True

    bucket, key = _parse_uri(uri)
    try:
        _get_client().head_object(Bucket=bucket, Key=key)
        return True
    except Exception:
        return False


def public_url(uri: str) -> str:
    """
    Return a public HTTPS URL for an R2 object.

    If R2_PUBLIC_URL is set, uses the CDN prefix.
    Otherwise returns a presigned URL (valid 1 hour).
    """
    if _STUB:
        return uri

    bucket, key = _parse_uri(uri)

    pub = _public_url_prefix()
    if pub:
        return f"{pub}/{key}"

    return _get_client().generate_presigned_url(
        "get_object",
        Params={"Bucket": bucket, "Key": key},
        ExpiresIn=3600,
    )


# ── Helpers ───────────────────────────────────────────────────────────────────

def _make_uri(bucket: str, key: str) -> str:
    pub = _public_url_prefix()
    if pub:
        return f"{pub}/{key}"
    return f"r2://{bucket}/{key}"


def _parse_uri(uri: str) -> tuple[str, str]:
    """Parse r2://<bucket>/<key> → (bucket, key). Also handles https:// public URLs."""
    if uri.startswith("r2://"):
        without_scheme = uri[5:]
        bucket, _, key = without_scheme.partition("/")
        return bucket, key
    pub = _public_url_prefix()
    if uri.startswith("https://") and pub and uri.startswith(pub):
        key = uri[len(pub):].lstrip("/")
        return _default_bucket(), key
    # Legacy gs:// URIs (golden fixtures) — strip scheme
    if uri.startswith("gs://"):
        without_scheme = uri[5:]
        bucket, _, key = without_scheme.partition("/")
        return bucket, key
    raise ValueError(f"Cannot parse storage URI: {uri!r}")
