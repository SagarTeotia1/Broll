-- BRoll Pipeline: initial schema migration
-- Apply via: python scripts/migrate.py

CREATE EXTENSION IF NOT EXISTS "pgcrypto";
CREATE EXTENSION IF NOT EXISTS "pg_trgm";

-- ────────────────────────────────────────────────────────────
-- Schema version tracking
-- ────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS schema_migrations (
    migration_id TEXT PRIMARY KEY,
    applied_at   TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- ────────────────────────────────────────────────────────────
-- Projects
-- ────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS projects (
    project_id   UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    client_id    TEXT NOT NULL,
    title        TEXT NOT NULL,
    footage_type TEXT NOT NULL DEFAULT 'default',
    created_at   TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    meta         JSONB NOT NULL DEFAULT '{}'
);

CREATE INDEX IF NOT EXISTS proj_client_idx ON projects (client_id);

-- ────────────────────────────────────────────────────────────
-- Task queue (SELECT … FOR UPDATE SKIP LOCKED pattern)
-- ────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS tasks (
    task_id      TEXT PRIMARY KEY,
    project_id   UUID NOT NULL REFERENCES projects(project_id) ON DELETE CASCADE,
    client_id    TEXT NOT NULL,
    status       TEXT NOT NULL DEFAULT 'pending'
                     CHECK (status IN ('pending','claimed','running','done','failed','cancelled')),
    priority     SMALLINT NOT NULL DEFAULT 5,
    proxy_uri    TEXT NOT NULL,
    wav_uri      TEXT NOT NULL,
    original_uri TEXT,
    claimed_by   TEXT,
    claimed_at   TIMESTAMPTZ,
    started_at   TIMESTAMPTZ,
    completed_at TIMESTAMPTZ,
    error_msg    TEXT,
    retry_count  SMALLINT NOT NULL DEFAULT 0,
    max_retries  SMALLINT NOT NULL DEFAULT 3,
    phase_cursor JSONB NOT NULL DEFAULT '{}',
    created_at   TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at   TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS tasks_pending_idx ON tasks (priority ASC, created_at ASC)
    WHERE status = 'pending';
CREATE INDEX IF NOT EXISTS tasks_project_idx ON tasks (project_id);

-- ────────────────────────────────────────────────────────────
-- Chunk nodes (permanent knowledge store)
-- ────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS chunk_nodes (
    chunk_id         TEXT PRIMARY KEY,
    project_id       UUID NOT NULL REFERENCES projects(project_id) ON DELETE CASCADE,
    client_id        TEXT NOT NULL,
    task_id          TEXT REFERENCES tasks(task_id),
    schema_version   TEXT NOT NULL DEFAULT '1.0.0',

    -- Temporal
    tc_in            DOUBLE PRECISION NOT NULL,
    tc_out           DOUBLE PRECISION NOT NULL,
    j_cut_audio_in   DOUBLE PRECISION,
    l_cut_audio_out  DOUBLE PRECISION,
    candidate_in     DOUBLE PRECISION,
    candidate_out    DOUBLE PRECISION,

    -- Classification
    chunk_type       TEXT NOT NULL DEFAULT 'UNKNOWN',
    tier             TEXT NOT NULL DEFAULT 'STANDARD',

    -- VLM
    vlm_analysis     JSONB,

    -- Audio
    audio_lufs       DOUBLE PRECISION,
    audio_vad        JSONB,
    audio_events     JSONB NOT NULL DEFAULT '[]',
    beat_grid        JSONB,
    room_tone_db     DOUBLE PRECISION,

    -- Speech
    transcript       TEXT,
    words            JSONB NOT NULL DEFAULT '[]',
    speaker_id       TEXT,
    language         TEXT,

    -- Vision
    keyframe_uris    JSONB NOT NULL DEFAULT '[]',
    face_tracks      JSONB NOT NULL DEFAULT '[]',
    embedding_dino   JSONB,
    embedding_siglip JSONB,

    -- Multicam
    sync_group_id    TEXT,
    sync_role        TEXT,

    -- QA
    qa_passed        BOOLEAN NOT NULL DEFAULT FALSE,
    edit_priority    SMALLINT,

    -- Provenance (required — every row must have this)
    provenance       JSONB NOT NULL,

    created_at       TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at       TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS chunk_project_idx ON chunk_nodes (project_id);
CREATE INDEX IF NOT EXISTS chunk_client_idx  ON chunk_nodes (client_id);
CREATE INDEX IF NOT EXISTS chunk_type_idx    ON chunk_nodes (chunk_type, tier);
CREATE INDEX IF NOT EXISTS chunk_sync_idx    ON chunk_nodes (sync_group_id)
    WHERE sync_group_id IS NOT NULL;
CREATE INDEX IF NOT EXISTS chunk_transcript_fts ON chunk_nodes
    USING GIN (to_tsvector('simple', COALESCE(transcript, '')));
CREATE INDEX IF NOT EXISTS chunk_vlm_gin ON chunk_nodes USING GIN (vlm_analysis);

-- ────────────────────────────────────────────────────────────
-- Persons (project-scoped, DPDP-deletable)
-- ────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS persons (
    person_id        TEXT NOT NULL,
    project_id       UUID NOT NULL REFERENCES projects(project_id) ON DELETE CASCADE,
    client_id        TEXT NOT NULL,
    label            TEXT,
    embedding_mean   JSONB NOT NULL,
    appearance_count INTEGER NOT NULL DEFAULT 1,
    created_at       TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at       TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (person_id, project_id)
);

-- ────────────────────────────────────────────────────────────
-- Sync groups (multicam hook — Phase 1 schema, Phase 7+ usage)
-- ────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS sync_groups (
    sync_group_id TEXT PRIMARY KEY,
    project_id    UUID NOT NULL REFERENCES projects(project_id) ON DELETE CASCADE,
    role_map      JSONB NOT NULL DEFAULT '{}',
    created_at    TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- ────────────────────────────────────────────────────────────
-- QA log (Phase 11)
-- ────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS qa_log (
    qa_id     UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    chunk_id  TEXT NOT NULL REFERENCES chunk_nodes(chunk_id) ON DELETE CASCADE,
    phase     TEXT NOT NULL,
    checks    JSONB NOT NULL,
    passed    BOOLEAN NOT NULL,
    gated_at  TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- ────────────────────────────────────────────────────────────
-- updated_at auto-trigger
-- ────────────────────────────────────────────────────────────
CREATE OR REPLACE FUNCTION touch_updated_at()
RETURNS TRIGGER LANGUAGE plpgsql AS $$
BEGIN
    NEW.updated_at = NOW();
    RETURN NEW;
END;
$$;

DO $$ BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM pg_trigger WHERE tgname = 'tasks_updated_at'
    ) THEN
        CREATE TRIGGER tasks_updated_at
            BEFORE UPDATE ON tasks
            FOR EACH ROW EXECUTE FUNCTION touch_updated_at();
    END IF;

    IF NOT EXISTS (
        SELECT 1 FROM pg_trigger WHERE tgname = 'chunk_nodes_updated_at'
    ) THEN
        CREATE TRIGGER chunk_nodes_updated_at
            BEFORE UPDATE ON chunk_nodes
            FOR EACH ROW EXECUTE FUNCTION touch_updated_at();
    END IF;
END $$;

INSERT INTO schema_migrations (migration_id) VALUES ('001_initial')
    ON CONFLICT DO NOTHING;
