-- DPDP Act 2023 compliance tables
-- India Digital Personal Data Protection Act obligations

CREATE TABLE IF NOT EXISTS consent_records (
    consent_id   UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    client_id    TEXT NOT NULL,
    subject_id   TEXT NOT NULL,
    purpose      TEXT NOT NULL,
    lawful_basis TEXT NOT NULL,
    granted_at   TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    expires_at   TIMESTAMPTZ,
    withdrawn_at TIMESTAMPTZ
);

CREATE INDEX IF NOT EXISTS consent_subject_idx ON consent_records (client_id, subject_id);

CREATE TABLE IF NOT EXISTS erasure_requests (
    erasure_id   UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    client_id    TEXT NOT NULL,
    subject_id   TEXT NOT NULL,
    requested_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    completed_at TIMESTAMPTZ,
    status       TEXT NOT NULL DEFAULT 'pending'
                     CHECK (status IN ('pending','in_progress','completed','failed')),
    tombstone    JSONB
);

CREATE INDEX IF NOT EXISTS erasure_client_idx ON erasure_requests (client_id, status);

INSERT INTO schema_migrations (migration_id) VALUES ('002_dpdp')
    ON CONFLICT DO NOTHING;
