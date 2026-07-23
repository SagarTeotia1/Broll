.PHONY: help install migrate eval lint test clean \
        phase0 phase1 phase2 phase3 phase4 phase4-stub phase5 \
        phase6 phase7 phase8 phase9 phase11 no-triage-check

help:
	@echo "BRoll Pipeline"
	@echo "  install      Install all dependencies"
	@echo "  migrate      Run Postgres migrations"
	@echo "  phase0       Verify Phase 0 gate (golden set)"
	@echo "  phase1       Verify Phase 1 gate (licence + store)"
	@echo "  phase2       Measure worker speedup (stub mode)"
	@echo "  phase3       Structured output tests"
	@echo "  phase4       Verify Phase 4 gate (requires vLLM endpoint)"
	@echo "  phase4-stub  Verify Phase 4 gate in stub mode"
	@echo "  phase5       Verify Phase 5 gate (tier planner)"
	@echo "  phase6       Verify Phase 6 gate (audio: VAD + beats + events)"
	@echo "  phase7       Verify Phase 7 gate (TransNetV2 shot detection)"
	@echo "  phase8       Verify Phase 8 gate (word-boundary snapping)"
	@echo "  phase9       Verify Phase 9 gate (dual embeddings + Qdrant retrieval)"
	@echo "  phase11      Verify Phase 11 gate (edit brain + QA + export)"
	@echo "  no-triage-check  Assert no triage prompt remains in vlm/"
	@echo "  eval         Run golden-set evaluation (phase 0)"
	@echo "  lint         Ruff + mypy"
	@echo "  test         Pytest (all phases, stub mode)"
	@echo "  clean        Remove pycache"

install:
	pip install -e ".[dev,vlm,ingest,audio,vision]"

migrate:
	python scripts/migrate.py

phase0:
	python -m broll.eval.score --phase 0 --golden-dir eval/golden/annotations/ --no-gcs

phase1:
	python scripts/licence_check.py --ci
	pytest tests/test_hash.py tests/test_store.py -v

phase2:
	STUB_VLM=true python -m broll.queue.worker --measure-speedup

phase3:
	pytest tests/test_structured_output.py -v --tb=short

phase4-stub:
	STUB_VLM=true python -m broll.eval.score --phase 4 --golden-dir eval/golden/annotations/ --no-gcs

phase4:
	VLLM_ENDPOINT=http://localhost:8100 python -m broll.eval.score --phase 4 --golden-dir eval/golden/annotations/

phase5:
	pytest tests/test_tier_planner.py -v --tb=short
	python -m broll.eval.score --phase 5 --golden-dir eval/golden/annotations/ --no-gcs

phase6:
	STUB_AUDIO=true pytest tests/test_audio.py -v --tb=short
	STUB_AUDIO=true python -m broll.eval.score --phase 6 --golden-dir eval/golden/annotations/ --no-gcs

phase7:
	STUB_SHOTS=true pytest tests/test_shots.py tests/test_chunker.py -v --tb=short
	STUB_SHOTS=true python -m broll.eval.score --phase 7 --golden-dir eval/golden/annotations/ --no-gcs

phase8:
	pytest tests/test_timeline.py -v --tb=short
	python -m broll.eval.score --phase 8 --golden-dir eval/golden/annotations/ --no-gcs

phase9:
	STUB_EMBEDDING=true STUB_QDRANT=true pytest tests/test_retrieval.py -v --tb=short
	STUB_EMBEDDING=true STUB_QDRANT=true python -m broll.eval.score --phase 9 --golden-dir eval/golden/annotations/ --no-gcs

phase11:
	STUB_FACES=true pytest tests/test_faces.py tests/test_edit_brain.py tests/test_export.py -v --tb=short
	STUB_FACES=true python -m broll.eval.score --phase 11 --golden-dir eval/golden/annotations/ --no-gcs

no-triage-check:
	@grep -r "triage" vlm/ && echo "ERROR: triage found in vlm/" && exit 1 || echo "[PASS] No triage prompt found in vlm/"

eval:
	python -m broll.eval.score --phase 0 --golden-dir eval/golden/annotations/

lint:
	ruff check broll/ scripts/ eval/ tests/ --fix
	mypy broll/ --ignore-missing-imports

test:
	pytest tests/ -v --tb=short

clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -name "*.pyc" -delete 2>/dev/null || true
	find . -name ".mypy_cache" -exec rm -rf {} + 2>/dev/null || true
