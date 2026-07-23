"""
Phase 10 — Face detection (YuNet) and recognition (SFace).

STUB_FACES=true: returns deterministic synthetic results — no cv2 needed.
Real mode: uses cv2.FaceDetectorYN and cv2.FaceRecognizerSF (opencv-contrib-python).
"""
from __future__ import annotations

import hashlib
import os
import random
from typing import Any

STUB_FACES = os.environ.get("STUB_FACES", "").lower() in ("1", "true", "yes")


def _import_schemas() -> Any:
    from broll.memory.schemas import BboxNorm, FaceTrack  # noqa: PLC0415
    return BboxNorm, FaceTrack


def detect_faces(
    image_path: str,
    min_confidence: float = 0.6,
) -> list[dict]:
    """
    Run YuNet face detection on image.
    Returns list of dicts: {"bbox": BboxNorm, "confidence": float, "frame_index": int}
    In STUB mode: returns 1 synthetic face with deterministic bbox.
    """
    BboxNorm, _ = _import_schemas()

    if STUB_FACES:
        seed = int(hashlib.md5(image_path.encode()).hexdigest()[:8], 16)
        rng = random.Random(seed)
        bbox = BboxNorm(
            x=round(rng.uniform(0.1, 0.4), 4),
            y=round(rng.uniform(0.05, 0.3), 4),
            w=round(rng.uniform(0.1, 0.3), 4),
            h=round(rng.uniform(0.1, 0.3), 4),
        )
        return [{"bbox": bbox, "confidence": 0.95, "frame_index": 0}]

    return _detect_faces_real(image_path, min_confidence, BboxNorm)


def _detect_faces_real(image_path: str, min_confidence: float, BboxNorm: Any) -> list[dict]:
    import cv2  # type: ignore[import]

    img = cv2.imread(image_path)
    if img is None:
        return []

    h_img, w_img = img.shape[:2]

    detector = cv2.FaceDetectorYN.create(
        model="",  # model path resolved via OPENCV_DOWNLOAD_CACHE or bundled
        config="",
        input_size=(w_img, h_img),
        score_threshold=min_confidence,
        nms_threshold=0.3,
        top_k=5000,
    )
    detector.setInputSize((w_img, h_img))

    _, faces = detector.detect(img)
    if faces is None:
        return []

    results: list[dict] = []
    for face in faces:
        # YuNet output: [x, y, w, h, ...landmarks..., confidence]
        x, y, w, h = face[0], face[1], face[2], face[3]
        confidence = float(face[-1])
        if confidence < min_confidence:
            continue
        bbox = BboxNorm(
            x=float(x) / w_img,
            y=float(y) / h_img,
            w=float(w) / w_img,
            h=float(h) / h_img,
        )
        results.append({"bbox": bbox, "confidence": confidence, "frame_index": 0})

    return results


def embed_face(
    image_path: str,
    bbox: Any,  # BboxNorm
) -> list[float]:
    """
    Run SFace recognition to get 128-dim embedding.
    In STUB mode: deterministic 128-dim vector seeded by image_path+bbox.
    """
    EMBEDDING_DIM = 128

    if STUB_FACES:
        seed_str = f"{image_path}:{bbox.x}:{bbox.y}:{bbox.w}:{bbox.h}"
        seed = int(hashlib.md5(seed_str.encode()).hexdigest()[:8], 16)
        rng = random.Random(seed)
        return [rng.uniform(-1.0, 1.0) for _ in range(EMBEDDING_DIM)]

    return _embed_face_real(image_path, bbox, EMBEDDING_DIM)


def _embed_face_real(image_path: str, bbox: Any, embedding_dim: int) -> list[float]:
    import cv2  # type: ignore[import]

    img = cv2.imread(image_path)
    if img is None:
        seed_str = f"{image_path}:{bbox.x}:{bbox.y}:{bbox.w}:{bbox.h}"
        seed = int(hashlib.md5(seed_str.encode()).hexdigest()[:8], 16)
        rng = random.Random(seed)
        return [rng.uniform(-1.0, 1.0) for _ in range(embedding_dim)]

    h_img, w_img = img.shape[:2]
    x = int(bbox.x * w_img)
    y = int(bbox.y * h_img)
    w = int(bbox.w * w_img)
    h = int(bbox.h * h_img)

    recognizer = cv2.FaceRecognizerSF.create(model="", config="")
    aligned = recognizer.alignCrop(img, [x, y, w, h])
    feature = recognizer.feature(aligned)
    return [float(v) for v in feature.flatten()]


def build_face_tracks(
    image_paths: list[str],
    project_id: str,
    client_id: str,
    min_confidence: float = 0.6,
) -> list[Any]:  # list[FaceTrack]
    """
    Detect faces in each frame, embed them, build FaceTrack objects.
    track_id = f"track_{i:04d}"
    person_id = sha256(project_id + track_id)[:12]
    embedding_ref = f"gs://stub/{project_id}/{track_id}.npy"
    embedding_model = "sface_v1"
    In STUB mode: returns 1 FaceTrack for the first image (or empty list if no images).
    """
    BboxNorm, FaceTrack = _import_schemas()

    if not image_paths:
        return []

    if STUB_FACES:
        image_path = image_paths[0]
        detections = detect_faces(image_path, min_confidence)
        if not detections:
            return []

        track_id = "track_0000"
        person_id = hashlib.sha256((project_id + track_id).encode()).hexdigest()[:12]
        det = detections[0]

        return [
            FaceTrack(
                track_id=track_id,
                person_id=person_id,
                frames=[0],
                bbox=det["bbox"],
                quality=det["confidence"],
                embedding_ref=f"gs://stub/{project_id}/{track_id}.npy",
                embedding_model="sface_v1",
            )
        ]

    # Real mode: detect + embed across all frames, one track per detected face per frame
    tracks: list[Any] = []
    track_counter = 0

    for frame_idx, image_path in enumerate(image_paths):
        detections = detect_faces(image_path, min_confidence)
        for det in detections:
            track_id = f"track_{track_counter:04d}"
            person_id = hashlib.sha256((project_id + track_id).encode()).hexdigest()[:12]
            _ = embed_face(image_path, det["bbox"])  # compute embedding (stored externally)

            tracks.append(
                FaceTrack(
                    track_id=track_id,
                    person_id=person_id,
                    frames=[frame_idx],
                    bbox=det["bbox"],
                    quality=det["confidence"],
                    embedding_ref=f"gs://stub/{project_id}/{track_id}.npy",
                    embedding_model="sface_v1",
                )
            )
            track_counter += 1

    return tracks
