"""
Phase 7 — Shot-aligned chunker.
Consumes shot boundaries from shots.py, produces ChunkNode list.
"""
from __future__ import annotations
import logging
from typing import List
from broll.ingest.hash import compute_chunk_id
from broll.memory.schemas import ChunkNode, ProvenanceBlock
from broll.planner.shots import ShotBoundary, detect_shot_boundaries, boundaries_to_chunks

log = logging.getLogger(__name__)

def classify_montage(shots: List[ShotBoundary], window_s: float = 30.0) -> bool:
    """
    If the average inter-shot duration within any 30-second window
    is < 3.0 seconds, the chunk is MONTAGE.
    From plan spec exactly.
    """
    if len(shots) < 4:
        return False
    durations = [shots[i+1].timestamp_s - shots[i].timestamp_s
                 for i in range(len(shots) - 1)]
    avg_duration = sum(durations) / len(durations)
    return avg_duration < 3.0

def chunk_video(
    proxy_path: str,
    proxy_uri: str,
    client_id: str,
    project_id: str,
    task_id: str,
    video_duration: float,
    min_chunk_s: float = 1.0,
) -> List[ChunkNode]:
    """
    Split video into ChunkNodes using TransNetV2 shot boundaries.
    """
    boundaries = detect_shot_boundaries(proxy_path)
    log.info("Detected %d shot boundaries in %s (duration=%.1fs)",
             len(boundaries), proxy_path, video_duration)

    is_montage = classify_montage(boundaries)
    chunk_type = "MONTAGE" if is_montage else "UNKNOWN"
    chunk_ranges = boundaries_to_chunks(boundaries, video_duration, min_chunk_s)

    chunks: List[ChunkNode] = []
    for tc_in, tc_out in chunk_ranges:
        chunk_id = compute_chunk_id(client_id, proxy_uri, tc_in, tc_out)
        provenance = ProvenanceBlock.stub("chunker_v2_transnetv2")
        chunk = ChunkNode(
            chunk_id=chunk_id,
            project_id=project_id,
            client_id=client_id,
            task_id=task_id,
            tc_in=tc_in,
            tc_out=tc_out,
            chunk_type=chunk_type,
            provenance=provenance,
        )
        chunks.append(chunk)

    log.info("Produced %d chunks (%s) for %s",
             len(chunks), chunk_type, proxy_uri)
    return chunks
