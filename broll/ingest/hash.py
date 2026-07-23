"""
BLAKE3 content-addressed chunk ID computation.
All chunk IDs are namespaced by client_id for privacy isolation (arch doc §5.2).
Two clients with identical video bytes produce different chunk_ids.
Cross-client dedup is a confidentiality leak — never share IDs across clients.
"""

from __future__ import annotations

import blake3 as _blake3


def compute_chunk_id(
    client_id: str,
    proxy_uri: str,
    tc_in: float,
    tc_out: float,
) -> str:
    """
    Derive a deterministic, globally-unique chunk ID.
    Re-running with identical inputs produces the same ID (idempotency).
    Re-wrapping a file does NOT change the ID (proxy_uri is stable per file).
    Re-encoding produces a different proxy_uri, therefore a different ID.
    """
    key = f"{client_id}|{proxy_uri}|{tc_in:.6f}|{tc_out:.6f}".encode("utf-8")
    return _blake3.blake3(key).hexdigest()


def compute_proxy_hash(decoded_stream_bytes: bytes) -> str:
    """
    Hash of the DECODED proxy video stream (not the container).
    Used as the content address for the analysis — anchors the provenance block.
    Container re-wrap must NOT change this. Re-encode must.
    """
    return f"blake3:{_blake3.blake3(decoded_stream_bytes).hexdigest()}"


def compute_original_ref(
    head_bytes: bytes,
    tail_bytes: bytes,
    file_size: int,
    duration_s: float,
    filename: str,
) -> str:
    """
    Cheap identity for the on-premise original file (§3.0b).
    Uses first+last 64MB + size + duration + filename.
    NOT used for analysis — only for FCPXML conform linkage.
    Full decode of 1 TB on client laptop is too expensive.
    """
    payload = (
        head_bytes
        + tail_bytes
        + str(file_size).encode("utf-8")
        + f"{duration_s:.3f}".encode("utf-8")
        + filename.encode("utf-8")
    )
    return f"blake3:{_blake3.blake3(payload).hexdigest()}"
