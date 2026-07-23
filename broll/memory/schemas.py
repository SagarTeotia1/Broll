"""
Canonical Pydantic v2 schemas for the BRoll Context Pipeline.
ALL other modules import from here. Never redefine these types elsewhere.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field

# ──────────────────────────────────────────────────────────────
# Literal type aliases
# ──────────────────────────────────────────────────────────────
SchemaVersion = Literal["1.0.0"]
ChunkType = Literal["BROLL", "INTERVIEW", "MONTAGE", "AROLL", "TITLE_CARD", "UNKNOWN"]
TierType = Literal["PREMIUM", "STANDARD", "ARCHIVAL", "REJECT"]
TaskStatus = Literal["pending", "claimed", "running", "done", "failed", "cancelled"]
SyncRole = Literal["primary", "secondary", "iso"]

ShotType = Literal[
    "EXTREME_WIDE", "WIDE", "MEDIUM_WIDE", "MEDIUM", "MEDIUM_CLOSE_UP",
    "CLOSE_UP", "EXTREME_CLOSE_UP", "INSERT", "CUTAWAY", "AERIAL", "UNKNOWN",
]
CameraMovement = Literal[
    "STATIC", "PAN_LEFT", "PAN_RIGHT", "TILT_UP", "TILT_DOWN",
    "ZOOM_IN", "ZOOM_OUT", "DOLLY_IN", "DOLLY_OUT", "HANDHELD", "UNKNOWN",
]
EmotionalTone = Literal[
    "JOYFUL", "CELEBRATORY", "SOMBER", "TENSE", "NEUTRAL",
    "ENERGETIC", "CALM", "CONFIDENT", "CONFUSED", "UNKNOWN",
]
AudioEventType = Literal[
    "laughter", "applause", "cheer", "music", "silence", "noise", "speech", "unknown",
]
OnScreenTextRole = Literal[
    "TITLE_CARD", "LOWER_THIRD", "WATERMARK", "FORMULA", "CAPTION", "OTHER",
]
SnapType = Literal["WORD_BOUNDARY", "SILENCE_GAP", "FRAME_ACCURATE", "SENTENCE"]


# ──────────────────────────────────────────────────────────────
# Provenance — stamped on every node write
# ──────────────────────────────────────────────────────────────

class ProvenanceBlock(BaseModel):
    """Immutable record of how a node was produced. Required on every chunk_nodes row."""

    schema_version: SchemaVersion = "1.0.0"
    pipeline_version: str = "dev"
    model_id: str
    model_commit: str = "unknown"
    prompt_hash: str = "none"
    sampling_params: Dict[str, Any] = Field(default_factory=dict)
    inference_host: str = "localhost"
    inference_latency_ms: float = 0.0
    pass_name: str
    created_at_unix: float = Field(default_factory=time.time)

    @classmethod
    def stub(cls, pass_name: str = "stub") -> "ProvenanceBlock":
        """Minimal provenance for tests and Phase 0/1 scaffolding."""
        return cls(model_id="stub", pass_name=pass_name)


# ──────────────────────────────────────────────────────────────
# Sub-models
# ──────────────────────────────────────────────────────────────

class WordAlignment(BaseModel):
    """Word-level ASR timestamp from Phase 5b aligner."""
    word: str
    start: float   # seconds
    end: float     # seconds
    confidence: float


class AudioVAD(BaseModel):
    """Silero VAD output — silence/speech segments."""
    segments: List[tuple[float, float]]   # [(start_s, end_s), ...]
    model_id: str


class AudioEvent(BaseModel):
    """Single detected audio event (laughter, applause, etc.)."""
    event_type: AudioEventType
    start: float   # seconds
    end: float
    confidence: float


class BeatGrid(BaseModel):
    """Beat detection output for music-synced cutting."""
    bpm: float
    downbeats: List[float]   # downbeat timestamps in seconds
    beats: List[float]       # all beat timestamps


class BboxNorm(BaseModel):
    """Normalised bounding box [0, 1]."""
    x: float
    y: float
    w: float
    h: float


class FaceTrack(BaseModel):
    """One tracked face across frames within a chunk."""
    track_id: str
    person_id: str          # project-scoped (not video-scoped)
    frames: List[int]       # frame indices where face was detected
    bbox: BboxNorm
    quality: float          # detection confidence 0–1
    embedding_ref: str      # gs:// URI to stored SFace embedding blob
    embedding_model: str    # e.g. "sface_v1"


class EmbeddingRef(BaseModel):
    """Pointer to a stored embedding vector."""
    uri: str
    model: str
    version: int = 1


class Keyframe(BaseModel):
    """One sampled frame within a chunk, with persisted JPEG and embeddings."""
    timestamp: float      # seconds
    frame_index: int
    frame_ref: str        # gs:// URI to persisted JPEG
    dino_ref: Optional[EmbeddingRef] = None
    siglip_ref: Optional[EmbeddingRef] = None


class OnScreenText(BaseModel):
    """Text detected on screen by VLM OCR (§3.11)."""
    text: str
    role: OnScreenTextRole
    bbox: Optional[BboxNorm] = None
    confidence: float = 1.0


class Setting(BaseModel):
    """Shooting environment metadata."""
    interior: Optional[bool] = None
    location_class: Optional[str] = None
    lighting: Optional[str] = None


class CandidateInOut(BaseModel):
    """Frame-accurate edit in/out point with word-boundary snap (Phase 8)."""
    in_ts: float
    out_ts: float
    in_frame: int
    out_frame: int
    handle_frames: int = 12
    snap: SnapType = "FRAME_ACCURATE"
    quality: float = 0.5


class VLMAnalysis(BaseModel):
    """Structured output from Pass 1 VLM chunk analysis (Phase 3+)."""
    shot_type: ShotType = "UNKNOWN"
    camera_movement: CameraMovement = "UNKNOWN"
    setting: Optional[Setting] = None
    action_summary: str = ""
    on_screen_text: List[OnScreenText] = Field(default_factory=list)
    visual_quality_flags: List[str] = Field(default_factory=list)
    emotional_tone: EmotionalTone = "UNKNOWN"
    notes: str = ""
    cut_worthy: bool = False
    cut_reason: str = ""
    b_roll_suitable: bool = False
    candidate_in_out: List[CandidateInOut] = Field(default_factory=list)


# ──────────────────────────────────────────────────────────────
# Core domain models
# ──────────────────────────────────────────────────────────────

class ChunkNode(BaseModel):
    """
    The atomic unit of the BRoll knowledge store.
    Written once, never regenerated except on explicit schema migration.
    chunk_id = BLAKE3(client_id|proxy_uri|tc_in|tc_out) — namespaced by client.
    """

    chunk_id: str
    project_id: str
    client_id: str
    task_id: Optional[str] = None
    schema_version: SchemaVersion = "1.0.0"

    # ── Temporal ────────────────────────────────────────────
    tc_in: float
    tc_out: float
    j_cut_audio_in: Optional[float] = None    # audio starts before video cut (J-cut)
    l_cut_audio_out: Optional[float] = None   # audio extends past video cut (L-cut)
    candidate_in: Optional[float] = None      # word-boundary-snapped edit in
    candidate_out: Optional[float] = None     # word-boundary-snapped edit out

    # ── Classification ──────────────────────────────────────
    chunk_type: ChunkType = "UNKNOWN"
    tier: TierType = "STANDARD"

    # ── VLM outputs ─────────────────────────────────────────
    vlm_analysis: Optional[VLMAnalysis] = None
    # Phase 4 multi-pass VLM outputs — raw dicts from structured JSON responses
    vlm_scene: Optional[Dict[str, Any]] = None       # scene_v1 pass output
    vlm_action: Optional[Dict[str, Any]] = None      # action_v1 pass output
    vlm_motion: Optional[Dict[str, Any]] = None      # motion_v1 pass output
    vlm_technical: Optional[Dict[str, Any]] = None   # technical_v1 pass output
    vlm_emotion: Optional[Dict[str, Any]] = None     # emotion_v1 pass output

    # ── Audio ───────────────────────────────────────────────
    audio_lufs: Optional[float] = None
    audio_vad: Optional[AudioVAD] = None
    audio_events: List[AudioEvent] = Field(default_factory=list)
    beat_grid: Optional[BeatGrid] = None
    room_tone_db: Optional[float] = None

    # ── Speech ──────────────────────────────────────────────
    transcript: Optional[str] = None
    words: List[WordAlignment] = Field(default_factory=list)
    speaker_id: Optional[str] = None
    language: Optional[str] = None

    # ── Vision ──────────────────────────────────────────────
    keyframes: List[Keyframe] = Field(default_factory=list)
    face_tracks: List[FaceTrack] = Field(default_factory=list)
    embedding_dino: Optional[List[float]] = None
    embedding_siglip: Optional[List[float]] = None

    # ── Multicam sync ───────────────────────────────────────
    sync_group_id: Optional[str] = None
    sync_role: Optional[SyncRole] = None

    # ── QA / retrieval ──────────────────────────────────────
    qa_passed: bool = False
    edit_priority: Optional[int] = None

    # ── Provenance (required) ────────────────────────────────
    provenance: ProvenanceBlock

    @property
    def duration(self) -> float:
        return self.tc_out - self.tc_in

    @property
    def face_ids(self) -> List[str]:
        return [t.person_id for t in self.face_tracks]

    @property
    def keyframe_uris(self) -> List[str]:
        return [k.frame_ref for k in self.keyframes]


class TaskRow(BaseModel):
    """Task queue entry — maps one-to-one with tasks table rows."""
    task_id: str
    project_id: str
    client_id: str
    status: TaskStatus = "pending"
    priority: int = 5
    proxy_uri: str
    wav_uri: str
    original_uri: Optional[str] = None
    claimed_by: Optional[str] = None
    phase_cursor: Dict[str, Any] = Field(default_factory=dict)
    retry_count: int = 0
    max_retries: int = 3


class PersonRecord(BaseModel):
    """Project-scoped person identity, DPDP-deletable."""
    person_id: str          # sha256(project_id + cluster_id)[:12]
    project_id: str
    client_id: str
    label: Optional[str] = None
    embedding_mean: List[float]
    appearance_count: int = 1


class SyncGroup(BaseModel):
    """Multicam sync group — links files from the same shoot moment."""
    sync_group_id: str
    project_id: str
    role_map: Dict[str, SyncRole] = Field(default_factory=dict)   # {task_id: role}


# ──────────────────────────────────────────────────────────────
# Phase 3 VLM pass output models — one per pass
# Mirrors the JSON schemas in vlm/schemas/*.json exactly.
# ──────────────────────────────────────────────────────────────

class SceneOutput(BaseModel):
    """Validated output from scene_pass_v1."""
    scene_type: Literal["INTERIOR", "EXTERIOR", "STUDIO", "UNKNOWN"]
    location: str
    time_of_day: Literal["DAY", "NIGHT", "GOLDEN_HOUR", "BLUE_HOUR", "OVERCAST", "UNKNOWN"]
    description: str
    confidence: float


class ActionOutput(BaseModel):
    """Validated output from action_pass_v1."""
    primary_action: str
    secondary_actions: List[str]
    subject_count: int
    activity_intensity: Literal["LOW", "MEDIUM", "HIGH"]
    confidence: float


class MotionOutput(BaseModel):
    """Validated output from motion_pass_v1."""
    camera_movement: Literal["STATIC", "PAN", "TILT", "ZOOM", "DOLLY", "HANDHELD", "CRANE", "UNKNOWN"]
    motion_energy: float
    diversity_score: float
    shot_type: Literal["WIDE", "MEDIUM", "CLOSE_UP", "EXTREME_CLOSE_UP", "AERIAL", "UNKNOWN"]
    composition_quality: float
    confidence: float


class TechnicalOutput(BaseModel):
    """Validated output from technical_pass_v1."""
    sharpness: float
    exposure: float
    noise_score: float
    colour_grading: Literal["FLAT", "NATURAL", "STYLISED", "LOG", "UNKNOWN"]
    artifacts: List[str]
    overall_quality: float
    broadcast_safe: bool
    confidence: float


class PersonEmotion(BaseModel):
    """Emotion reading for one detected person within a chunk."""
    person_idx: int
    emotion: str
    confidence: float


class EmotionOutput(BaseModel):
    """Validated output from emotion_pass_v1."""
    dominant_emotion: Literal["HAPPY", "SAD", "NEUTRAL", "EXCITED", "TENSE", "SURPRISED", "ANGRY", "UNKNOWN"]
    emotional_intensity: float
    mood_valence: Literal["POSITIVE", "NEGATIVE", "NEUTRAL"]
    engagement_level: float
    per_person_emotions: List[PersonEmotion]
    confidence: float
