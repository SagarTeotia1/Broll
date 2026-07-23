"""
DPDP Act 2023 compliance hooks.
These are stubs — MUST be fully implemented before any production deployment
that processes faces or voices of real individuals.

Each function documents exactly what the full implementation must do.
"""

from __future__ import annotations

from typing import Any, Dict, Optional


def record_consent(
    subject_id: str,
    client_id: str,
    purpose: str,
    lawful_basis: str,
    expires_at: Optional[str] = None,
) -> str:
    """
    Record that a data subject has given consent for a specific processing purpose.

    Full implementation must:
    1. INSERT INTO consent_records (client_id, subject_id, purpose, lawful_basis, expires_at)
    2. Return the generated consent_id UUID

    Must be called BEFORE any face or voice processing of third-party subjects.
    Training-data-consent is a SEPARATE purpose from 'face_recognition' — different opt-in.

    Args:
        subject_id: hashed identifier for the subject
        client_id: the production house / client who owns the footage
        purpose: 'face_recognition' | 'voice_processing' | 'training_data'
        lawful_basis: 'consent' | 'legitimate_interest'
        expires_at: ISO-8601 expiry datetime, or None for no expiry

    Returns:
        consent_id UUID string
    """
    raise NotImplementedError(
        "record_consent not implemented. "
        "Wire to INSERT INTO consent_records before production deployment."
    )


def handle_erasure_request(
    subject_id: str,
    client_id: str,
    requester: str,
) -> str:
    """
    Process a DPDP erasure request for a data subject.

    Full implementation must (in a single transaction):
    1. DELETE embedding blobs from object storage for all face_tracks with this person_id
    2. DELETE vectors from Qdrant for this person_id
    3. UPDATE chunk_nodes: set face_tracks = jsonb minus tracks for this person_id
       (keep the track shell, remove embedding_ref and bbox — keep the existence record)
    4. DELETE FROM persons WHERE person_id = subject_id AND client_id = client_id
    5. INSERT INTO erasure_requests (tombstone) a record of what was deleted
    6. NOT trigger re-analysis — erasure does not invalidate analysis

    IMPORTANT: Erasure recurrence is expected and undisclosable.
    The next ingest containing this subject will re-cluster them as a new person_id.
    Client-facing language must explicitly state:
    "Erasure applies to already-processed footage. Newly ingested footage is processed fresh."

    Returns:
        erasure_id UUID string
    """
    raise NotImplementedError(
        "handle_erasure_request not implemented. "
        "Implement before any production deployment processing wedding guest faces."
    )


def export_subject_data(
    subject_id: str,
    client_id: str,
) -> Dict[str, Any]:
    """
    Export all stored personal data for a subject (DPDP right to access).

    Full implementation must:
    1. SELECT all chunk_nodes rows where face_tracks contain this person_id
    2. Strip raw embedding blobs (not human-readable, not personal data per se)
    3. Return structured dict of all stored metadata: timestamps, chunk IDs, bbox coords

    Returns:
        dict with keys: subject_id, client_id, chunks (list), exported_at
    """
    raise NotImplementedError(
        "export_subject_data not implemented."
    )
