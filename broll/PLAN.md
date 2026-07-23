# BRoll Context Pipeline — Phase Implementation Plan

**Architecture version:** v3.1 | **Updated:** 2026-07-22  
**Target GPU:** H100 80GB India-region | **Ship criterion:** lowest ₹/footage-hour clearing all gates

---

## Repo Bootstrap (pre-Phase 0)

```bash
cd broll/
pip install -e ".[dev]"
cp .env.example .env       # set DATABASE_URL and VLLM_ENDPOINT
make migrate               # applies 001_initial.sql + 002_dpdp.sql
make phase0                # verify Phase 0 gate
```

---

## Phase 0 — Golden Set + Eval Harness (3.5 days)

**Status: COMPLETE (scaffolded)**

### Goal
Build ground-truth golden set and eval harness before any production code.
No phase ships without a passing gate. The golden set is the only artefact that cannot be retrofitted.

### Files (all written)
- `eval/metrics.py` — pure metric functions
- `eval/score.py` — eval runner CLI
- `eval/sweep.py` — parameter sweep driver (Phase 4)
- `eval/golden/manifest.json` — master clip list
- `eval/golden/README.md` — annotation schema docs
- `eval/golden/annotations/clip_001..003.json` — starter annotations (expand to 30+)
- `config/models.yaml` — model registry
- `config/sampling.yaml` — VLM params
- `config/tiers.yaml` — tier thresholds
- `memory/schemas.py` — canonical Pydantic schemas
- `pyproject.toml`, `.env.example`, `Makefile`

### Golden Set Requirements (complete before Phase 1)
- ≥5 BROLL, ≥5 INTERVIEW, ≥3 MONTAGE, ≥3 AROLL, ≥2 TITLE_CARD
- 12 edge cases: <2s clips, silent, pure music, rapid cuts, low light, Hinglish speech
- 20 min wedding + 20 min EdTech + 20 min talking-head
- Editor's in/out points for ≥10 clips
- 50+ Hinglish retrieval queries (Phase 9)

### Phase Gate
```bash
make phase0
# Expected:
# [PASS] n_clips: 3+ | schema_validation_passed: True | passed: True
```

### Passing JSON output
```json
{
  "phase": 0,
  "n_clips": 3,
  "manifest_valid": true,
  "schema_validation_passed": true,
  "all_uris_reachable": true,
  "passed": true,
  "message": "Phase 0 gate passed. Proceed to Phase 1."
}
```

---

## Phase 0b — Licence Email + DPDP Hooks (0.1 days)

**Status: COMPLETE (scaffolded)**

### Files (all written)
- `scripts/licence_check.py` — CI validator
- `scripts/dpdp_hooks.py` — compliance stubs

### Actions required (not automated)
1. Email InsightFace: `recognition-oss-pack@insightface.ai` — commercial licence inquiry
2. Draft DPDP training-data-consent clause (separate opt-in from processing)

### Phase Gate
```bash
python scripts/licence_check.py --ci
```

---

## Phase 1 — Content-Addressed IDs, Postgres Queue, Provenance (5 days)

**Status: COMPLETE (scaffolded)**

### Files (all written)
- `memory/schemas.py` — ChunkNode, TaskRow, ProvenanceBlock
- `memory/store.py` — async CRUD + SKIP LOCKED
- `memory/tree.py` — traversal helpers
- `memory/migrations/001_initial.sql` + `002_dpdp.sql`
- `ingest/hash.py` — BLAKE3 chunk IDs
- `queue/tasks.py`, `queue/worker.py`, `queue/supervisor.py`
- `infrastructure/ai/vlm_client.py` — VLM client (mock mode for Phase 1)
- `scripts/migrate.py`

### Phase Gate
```bash
make phase1
# Runs: python scripts/licence_check.py --ci
#       pytest tests/test_hash.py tests/test_store.py -v
```

### Expected (test_hash.py, no DB needed)
```
tests/test_hash.py::TestComputeChunkId::test_deterministic PASSED
tests/test_hash.py::TestComputeChunkId::test_client_namespaced PASSED
tests/test_hash.py::TestComputeChunkId::test_different_timecodes PASSED
tests/test_hash.py::TestComputeChunkId::test_returns_hex_string PASSED
tests/test_hash.py::TestComputeProxyHash::test_returns_prefixed_hex PASSED
tests/test_hash.py::TestComputeOriginalRef::test_deterministic PASSED
6 passed in 0.05s
```

### Expected (test_store.py, requires TEST_DATABASE_URL)
```
tests/test_store.py::test_enqueue_claim_complete PASSED
tests/test_store.py::test_enqueue_idempotent PASSED
tests/test_store.py::test_cursor_resume PASSED
tests/test_store.py::test_failed_task_retry PASSED
tests/test_store.py::test_failed_task_dead PASSED
tests/test_store.py::test_upsert_chunk_node PASSED
tests/test_store.py::test_upsert_chunk_node_idempotent PASSED
tests/test_store.py::test_chunk_duration_property PASSED
8 passed in 0.3s
```

---

## Phase 1b — Keyframe Persistence + Licence CI (0.3 days)

### Goal
Two additions: keyframe URI storage hook (already in schema), licence CI wired.

### Files
- `config/models.yaml` — already complete with approved fields
- Add `.github/workflows/licence_ci.yml` (Phase 1b task)

---

## Phase 2 — Remove Serial Dependency (2 days)

### Goal
Remove `prev_chunk_summary` from VLM prompt → single `asyncio.gather` → ~2× speedup.

### Files to modify
- `vlm/client.py` — replace serial loop with gather
- `vlm/prompts/chunk_analysis.py` — deterministic context only
- `vlm/passes/pass2_continuity.py` — text-only continuity stitch

---

## Phase 3 — guided_json + Pydantic Enums (2 days)

### Goal
`guided_json` + XGrammar → malformed output structurally impossible → delete retry loop.

---

## Phase 4 — EVS Sweep, Lock Config (3 days)

### Goal
Enable EVS, run 81-config sweep, check temporal fidelity, lock `sampling.yaml`.
Ship criterion: lowest ₹/footage-hour clearing all gates, across ≥2 SKUs.

---

## Phase 5 — Deterministic Tier Planner (3 days)

### Goal
Delete triage VLM prompt. Replace with `planner/tier.py` pure function (~1.4× speedup).

---

## Phase 5b — ASR Bake-Off + Alignment (2 days) ⚠️ HARD GATE

### Goal
Word-timestamp drift ≤ 80ms on code-switched spans. If this fails, Phase 8 cannot ship.

---

## Phase 6 — Audio Layer (4 days)

### Goal
VAD + beats + laughter detection + LUFS + room-tone. CPU-only, overlapped with GPU.

---

## Phase 7 — TransNetV2 + Shot-Aligned Chunking (2.5 days)

### Goal
Shot boundary F1 ≥ 0.90. MONTAGE as first-class chunk type.

---

## Phase 8 — candidate_in_out + Word-Boundary Snap (2 days)

### Goal
Frame-accurate in/out points. ≤6 frame error. Requires Phase 5b passing.

---

## Phase 9 — Dual Embeddings + Retrieval (2 days)

### Goal
DINOv2 + SigLIP-2 per keyframe. Retrieval recall@10 ≥ 0.75 on Hinglish queries.

---

## Phase 10 — Face Pipeline YuNet + SFace (2 days) ⚠️ LEGAL

### Goal
Apache-2.0 face pipeline. Project-scoped person_id. Send InsightFace email.

---

## Phase 11 — QA Gate + FCPXML + Priority Queue (4 days)

### Goal
Deterministic QA (if statements, not LLM). FCPXML export. Edit-time priority over ingest.

---

## Timeline

| Phase | Days | Cumulative |
|---|---|---|
| 0 + 0b | 3.6 | 3.6 |
| 1 + 1b | 5.3 | 8.9 |
| 2 | 2 | 10.9 |
| 3 | 2 | 12.9 |
| 4 | 3 | 15.9 |
| 5 + 5b | 5 | 20.9 |
| 6 | 4 | 24.9 |
| 7 | 2.5 | 27.4 |
| 8 | 2 | 29.4 |
| 9 | 2 | 31.4 |
| 10 | 2 | 33.4 |
| 11 | 4 | **37.4** |

**MVP: ~37 days. Phases 1–5 deliver ~80% of speedup in 14 days.**
