# BRoll Context Pipeline — Developer Guide

## What This Is

Cloud-hosted AI video analysis backend for Indian production houses and EdTech clients.
Upload footage proxies → analyse once, permanently → power an edit-assistant UI.

**Core promise: Analyse once, never re-analyse.** Every design decision flows from this.

## Stack

| Layer | Technology |
|---|---|
| Language | Python 3.11+ |
| Database | Postgres (psycopg3 async, SKIP LOCKED) |
| Vector store | Qdrant (hosted, per-client collections) |
| VLM serving | vLLM → Qwen3-VL-30B-A3B-Instruct-FP8 |
| GPU | H100 80GB India-region, on-demand hourly |
| Schemas | Pydantic v2, all in `memory/schemas.py` |
| Content addressing | BLAKE3, client-namespaced |

## Repo Layout

```
broll/
├── ingest/          probe.py  normalise.py  hash.py  proxy.py
├── planner/         shots.py  chunker.py  tier.py  plan_schema.py
├── audio/           vad.py  events.py  beats.py  loudness.py  roomtone.py
├── speech/          asr.py  align.py  diarize.py  reconcile.py
├── vision/          faces.py  cluster.py  dino.py  siglip.py
├── vlm/             client.py  prompts/  schemas/  passes/
├── memory/          store.py  tree.py  schemas.py  migrations/
├── index/           qdrant.py  hybrid_search.py
├── edit/            retrieve.py  brain.py  timeline.py  qa.py
├── export/          fcpxml.py  edl.py  render.py
├── queue/           tasks.py  worker.py  supervisor.py
├── eval/            golden/  score.py  sweep.py  metrics.py
└── config/          models.yaml  sampling.yaml  tiers.yaml
```

## Quick Start

```bash
cd broll/
cp .env.example .env            # fill DATABASE_URL
pip install -e ".[dev]"
make migrate                    # apply DB migrations
make phase0                     # verify Phase 0 gate
pytest tests/test_hash.py -v    # unit tests (no DB needed)
```

## Phase Gates — verify each before proceeding

| Phase | Gate command |
|---|---|
| 0 | `make phase0` |
| 0b | `python scripts/licence_check.py --ci` |
| 1 | `make phase1` |
| All | `make test` |

## Non-Negotiable Rules

1. **Eval first.** `eval/` is built before any production code. Every phase must pass its gate.
2. **Canonical schemas.** All Pydantic models live in `memory/schemas.py`. Never redefine elsewhere.
3. **Layer discipline.** Engines = pure functions. Services = call engines + DB. Routes = call services.
4. **AI isolation.** All VLM calls go through `infrastructure/ai/vlm_client.py` only.
5. **Client-namespaced IDs.** `chunk_id = BLAKE3(client_id|proxy_uri|tc_in|tc_out)`. Never cross-client.
6. **Provenance on every write.** Every `chunk_nodes` row carries a `provenance` JSONB block.
7. **SKIP LOCKED.** Task queue uses `SELECT … FOR UPDATE SKIP LOCKED`. No sleep-poll loops.
8. **enable_thinking = False always.** Raises ValueError if set to True. No exceptions.
9. **temperature = 0.0 always.** Reproducibility is a requirement.
10. **Licence CI blocks unapproved models.** Run `python scripts/licence_check.py --ci` before any new model.

## vLLM Launch (Phase 4+)

```bash
python -m vllm.entrypoints.openai.api_server \
  --model Qwen/Qwen3-VL-30B-A3B-Instruct-FP8 \
  --tensor-parallel-size 4 \
  --max-model-len 32768 \
  --quantization fp8 \
  --gpu-memory-utilization 0.92 \
  --enable-prefix-caching \
  --disable-log-requests \
  --port 8100 \
  --host 0.0.0.0 \
  --served-model-name qwen3-vl \
  --guided-decoding-backend xgrammar
```

SM120 (RTX PRO 6000 Blackwell) day-one: add `--attention-backend flash_attn`, measure decode tok/s, verify EVS engages.

## Unit Economics (target)

At ₹219/hr (H100 on-demand, Cyfuture):
- 0.37 GPU-hr per footage-hour × ₹219 = **₹81 COGS/footage-hr**
- 20 footage-hrs/client/month = **₹1,620 COGS/client/month**
- At ₹20,000 revenue → **92% gross margin**

At ₹92/hr (IndiaAI Mission subsidy — apply now):
- **₹681 COGS/client/month → 96.6% gross margin**
