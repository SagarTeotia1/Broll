"""
Tests for broll/ingest/hash.py — content-addressed chunk ID computation.
These tests require only blake3 — no database, no network.
"""


from broll.ingest.hash import compute_chunk_id, compute_proxy_hash, compute_original_ref


class TestComputeChunkId:
    def test_deterministic(self):
        """Same inputs always produce the same ID."""
        id1 = compute_chunk_id("client_abc", "gs://bucket/proxy.mp4", 0.0, 12.4)
        id2 = compute_chunk_id("client_abc", "gs://bucket/proxy.mp4", 0.0, 12.4)
        assert id1 == id2

    def test_client_namespaced(self):
        """Same video + same timecodes, different client → different ID."""
        id_a = compute_chunk_id("client_A", "gs://bucket/proxy.mp4", 0.0, 12.4)
        id_b = compute_chunk_id("client_B", "gs://bucket/proxy.mp4", 0.0, 12.4)
        assert id_a != id_b, "Cross-client collision: privacy isolation broken"

    def test_different_timecodes(self):
        """Different time ranges produce different IDs."""
        id1 = compute_chunk_id("client_abc", "gs://bucket/proxy.mp4", 0.0, 12.4)
        id2 = compute_chunk_id("client_abc", "gs://bucket/proxy.mp4", 12.4, 24.8)
        assert id1 != id2

    def test_different_uris(self):
        """Different proxy URIs produce different IDs."""
        id1 = compute_chunk_id("client_abc", "gs://bucket/file1.mp4", 0.0, 12.4)
        id2 = compute_chunk_id("client_abc", "gs://bucket/file2.mp4", 0.0, 12.4)
        assert id1 != id2

    def test_returns_hex_string(self):
        """Output is a hex string of expected length (BLAKE3 = 64 hex chars)."""
        chunk_id = compute_chunk_id("client_abc", "gs://bucket/proxy.mp4", 0.0, 12.4)
        assert isinstance(chunk_id, str)
        assert len(chunk_id) == 64
        assert all(c in "0123456789abcdef" for c in chunk_id)

    def test_float_precision(self):
        """Timecodes are formatted to 6 decimal places — small diffs produce different IDs."""
        id1 = compute_chunk_id("c", "gs://f.mp4", 0.000001, 12.4)
        id2 = compute_chunk_id("c", "gs://f.mp4", 0.000002, 12.4)
        assert id1 != id2


class TestComputeProxyHash:
    def test_returns_prefixed_hex(self):
        data = b"fake video stream bytes"
        h = compute_proxy_hash(data)
        assert h.startswith("blake3:")
        assert len(h) == 7 + 64  # "blake3:" + 64 hex chars

    def test_different_bytes_different_hash(self):
        h1 = compute_proxy_hash(b"stream_a")
        h2 = compute_proxy_hash(b"stream_b")
        assert h1 != h2

    def test_same_bytes_same_hash(self):
        data = b"identical stream"
        assert compute_proxy_hash(data) == compute_proxy_hash(data)


class TestComputeOriginalRef:
    def test_deterministic(self):
        ref1 = compute_original_ref(b"head", b"tail", 1_000_000, 120.0, "wedding.mp4")
        ref2 = compute_original_ref(b"head", b"tail", 1_000_000, 120.0, "wedding.mp4")
        assert ref1 == ref2

    def test_different_filename(self):
        ref1 = compute_original_ref(b"head", b"tail", 1_000_000, 120.0, "file_a.mp4")
        ref2 = compute_original_ref(b"head", b"tail", 1_000_000, 120.0, "file_b.mp4")
        assert ref1 != ref2

    def test_returns_prefixed_hex(self):
        ref = compute_original_ref(b"h", b"t", 100, 10.0, "f.mp4")
        assert ref.startswith("blake3:")
