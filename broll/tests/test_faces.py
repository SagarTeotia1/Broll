"""
Phase 10 tests — face detection, recognition, and clustering.
All tests run in STUB mode (no cv2, no GPU, no model download needed).
"""
import os

# Must set before any broll imports so STUB_FACES is read at module load time.
os.environ["STUB_FACES"] = "true"

import hashlib


from broll.memory.schemas import BboxNorm, FaceTrack
from broll.vision.faces import build_face_tracks, detect_faces, embed_face
from broll.vision.cluster import cluster_faces


# ---------------------------------------------------------------------------
# detect_faces tests
# ---------------------------------------------------------------------------

def test_detect_faces_stub_returns_list():
    """detect_faces returns a list (even for a fake path in stub mode)."""
    result = detect_faces("fake_image.jpg")
    assert isinstance(result, list)


def test_detect_faces_stub_has_bbox():
    """Each detection dict has a BboxNorm with x, y, w, h all in [0, 1]."""
    result = detect_faces("fake_image.jpg")
    assert len(result) >= 1
    for det in result:
        bbox = det["bbox"]
        assert isinstance(bbox, BboxNorm)
        assert 0.0 <= bbox.x <= 1.0
        assert 0.0 <= bbox.y <= 1.0
        assert 0.0 <= bbox.w <= 1.0
        assert 0.0 <= bbox.h <= 1.0


def test_detect_faces_stub_confidence_in_range():
    """Each detection has a confidence value in [0, 1]."""
    result = detect_faces("fake_image.jpg")
    assert len(result) >= 1
    for det in result:
        assert 0.0 <= det["confidence"] <= 1.0


# ---------------------------------------------------------------------------
# embed_face tests
# ---------------------------------------------------------------------------

def test_embed_face_stub_returns_128_dim():
    """embed_face returns a list of exactly 128 floats."""
    bbox = BboxNorm(x=0.1, y=0.05, w=0.2, h=0.25)
    result = embed_face("fake_image.jpg", bbox)
    assert isinstance(result, list)
    assert len(result) == 128


def test_embed_face_stub_is_deterministic():
    """Same image_path + bbox always produces the same 128-dim embedding."""
    bbox = BboxNorm(x=0.1, y=0.05, w=0.2, h=0.25)
    result_a = embed_face("deterministic_test.jpg", bbox)
    result_b = embed_face("deterministic_test.jpg", bbox)
    assert result_a == result_b


# ---------------------------------------------------------------------------
# build_face_tracks tests
# ---------------------------------------------------------------------------

def test_build_face_tracks_returns_face_tracks():
    """build_face_tracks returns a list of FaceTrack objects."""
    tracks = build_face_tracks(
        image_paths=["frame_001.jpg", "frame_002.jpg"],
        project_id="proj_abc",
        client_id="client_xyz",
    )
    assert isinstance(tracks, list)
    assert len(tracks) >= 1
    for track in tracks:
        assert isinstance(track, FaceTrack)
        assert track.track_id.startswith("track_")
        assert len(track.person_id) == 12
        assert track.embedding_model == "sface_v1"
        assert track.embedding_ref.startswith("gs://")


def test_build_face_tracks_empty_images():
    """build_face_tracks with empty image list returns empty list."""
    tracks = build_face_tracks(
        image_paths=[],
        project_id="proj_abc",
        client_id="client_xyz",
    )
    assert tracks == []


# ---------------------------------------------------------------------------
# cluster_faces tests
# ---------------------------------------------------------------------------

def test_cluster_faces_deduplicates_by_person_id():
    """Two FaceTracks with the same person_id collapse into 1 PersonRecord."""
    bbox = BboxNorm(x=0.1, y=0.1, w=0.2, h=0.2)
    shared_person_id = hashlib.sha256(b"proj_testtrack_0000").hexdigest()[:12]

    track_a = FaceTrack(
        track_id="track_0000",
        person_id=shared_person_id,
        frames=[0],
        bbox=bbox,
        quality=0.95,
        embedding_ref="gs://stub/proj_test/track_0000.npy",
        embedding_model="sface_v1",
    )
    track_b = FaceTrack(
        track_id="track_0001",
        person_id=shared_person_id,  # same person_id → should merge
        frames=[1],
        bbox=bbox,
        quality=0.90,
        embedding_ref="gs://stub/proj_test/track_0001.npy",
        embedding_model="sface_v1",
    )

    records = cluster_faces(
        face_tracks=[track_a, track_b],
        project_id="proj_test",
        client_id="client_test",
    )

    assert isinstance(records, list)
    assert len(records) == 1
    assert records[0].person_id == shared_person_id
    assert records[0].project_id == "proj_test"
    assert records[0].client_id == "client_test"
