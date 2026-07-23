#!/usr/bin/env bash
set -euo pipefail

# ---------------------------------------------------------------------------
# Color helpers
# ---------------------------------------------------------------------------
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Colour

info()    { echo -e "${GREEN}[INFO]${NC}  $*"; }
warn()    { echo -e "${YELLOW}[WARN]${NC}  $*"; }
error()   { echo -e "${RED}[ERROR]${NC} $*" >&2; }
die()     { error "$*"; exit 1; }

# ---------------------------------------------------------------------------
# 1. Python >= 3.11 check
# ---------------------------------------------------------------------------
info "Checking Python version..."

if ! command -v python3 &>/dev/null; then
  die "python3 not found. Install Python 3.11+ and re-run."
fi

PYTHON_VERSION=$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')
PYTHON_MAJOR=$(echo "$PYTHON_VERSION" | cut -d. -f1)
PYTHON_MINOR=$(echo "$PYTHON_VERSION" | cut -d. -f2)

if [[ "$PYTHON_MAJOR" -lt 3 ]] || { [[ "$PYTHON_MAJOR" -eq 3 ]] && [[ "$PYTHON_MINOR" -lt 11 ]]; }; then
  die "Python 3.11+ required, found ${PYTHON_VERSION}. Upgrade Python and re-run."
fi

info "Python ${PYTHON_VERSION} OK"

# ---------------------------------------------------------------------------
# 2. ffmpeg check
# ---------------------------------------------------------------------------
info "Checking ffmpeg..."

if ! command -v ffmpeg &>/dev/null; then
  error "ffmpeg not found. Install it with one of:"
  echo ""
  echo "  Ubuntu / Debian:   sudo apt-get update && sudo apt-get install -y ffmpeg"
  echo "  CentOS / RHEL:     sudo dnf install -y ffmpeg"
  echo "  macOS (Homebrew):  brew install ffmpeg"
  echo ""
  die "ffmpeg is required — aborting."
fi

info "ffmpeg $(ffmpeg -version 2>&1 | head -1 | awk '{print $3}') OK"

# ---------------------------------------------------------------------------
# 3. Create virtual environment
# ---------------------------------------------------------------------------
VENV_DIR=".venv"

if [[ ! -d "$VENV_DIR" ]]; then
  info "Creating virtual environment at ${VENV_DIR}..."
  python3 -m venv "$VENV_DIR"
else
  info "Virtual environment ${VENV_DIR} already exists — skipping creation"
fi

# ---------------------------------------------------------------------------
# 4. Activate virtual environment
# ---------------------------------------------------------------------------
info "Activating virtual environment..."
# shellcheck disable=SC1091
source "${VENV_DIR}/bin/activate"

# ---------------------------------------------------------------------------
# 5. Upgrade pip
# ---------------------------------------------------------------------------
info "Upgrading pip..."
pip install --upgrade pip --quiet

# ---------------------------------------------------------------------------
# 6. Install project in editable mode with dev extras
# ---------------------------------------------------------------------------
info "Installing project dependencies (all extras)..."
pip install -e ".[dev,audio,vision,vlm,ingest]" --quiet
if [[ -f "requirements/gpu.txt" ]]; then
  info "Installing GPU requirements..."
  pip install -r requirements/gpu.txt --quiet
fi

# ---------------------------------------------------------------------------
# 7. .env bootstrap
# ---------------------------------------------------------------------------
if [[ ! -f ".env" ]]; then
  if [[ -f ".env.example" ]]; then
    cp .env.example .env
    warn ".env created from .env.example — PLEASE fill in all required values before proceeding"
  else
    warn ".env.example not found; skipping .env creation. Create .env manually."
  fi
else
  info ".env already exists — skipping copy"
fi

# ---------------------------------------------------------------------------
# 8. Docker availability check
# ---------------------------------------------------------------------------
info "Checking Docker..."

if ! command -v docker &>/dev/null; then
  die "docker not found. Install Docker Engine: https://docs.docker.com/engine/install/"
fi

if ! docker info &>/dev/null; then
  die "Docker daemon is not running or current user lacks permission. Start Docker and re-run."
fi

info "Docker $(docker --version | awk '{print $3}' | tr -d ',') OK"

# ---------------------------------------------------------------------------
# 9. Start services via docker compose
# ---------------------------------------------------------------------------
info "Starting Docker services (postgres + redis)..."
docker compose up -d

info "Waiting for services to be healthy..."
WAIT_SECONDS=0
MAX_WAIT=60

until docker compose ps --format json 2>/dev/null \
  | python3 -c "
import sys, json
services = [json.loads(l) for l in sys.stdin if l.strip()]
unhealthy = [s['Name'] for s in services if s.get('Health','') not in ('healthy','')]
sys.exit(0 if not unhealthy else 1)
" 2>/dev/null; do
  if [[ $WAIT_SECONDS -ge $MAX_WAIT ]]; then
    warn "Services did not report healthy within ${MAX_WAIT}s — continuing anyway"
    break
  fi
  sleep 3
  WAIT_SECONDS=$((WAIT_SECONDS + 3))
  info "  Still waiting... (${WAIT_SECONDS}s elapsed)"
done

info "Services are up"

# ---------------------------------------------------------------------------
# 10. Database migrations
# ---------------------------------------------------------------------------
info "Running database migrations..."
python scripts/migrate.py

# ---------------------------------------------------------------------------
# 11. Phase 0 evaluation gate
# ---------------------------------------------------------------------------
info "Running Phase 0 evaluation gate..."
python -m broll.eval.score \
  --phase 0 \
  --golden-dir eval/golden/annotations/ \
  --no-gcs

# ---------------------------------------------------------------------------
# 12. Hash + licence tests
# ---------------------------------------------------------------------------
info "Running hash and licence tests..."
python -m pytest \
  tests/test_hash.py \
  tests/test_licence_check.py \
  -v --tb=short

# ---------------------------------------------------------------------------
# Success banner
# ---------------------------------------------------------------------------
echo ""
echo -e "${GREEN}╔══════════════════════════════════════════════════════════════╗${NC}"
echo -e "${GREEN}║                  BRoll VM setup complete!                    ║${NC}"
echo -e "${GREEN}╠══════════════════════════════════════════════════════════════╣${NC}"
echo -e "${GREEN}║  Services : docker compose ps                                ║${NC}"
echo -e "${GREEN}║  Activate : source .venv/bin/activate                        ║${NC}"
echo -e "${GREEN}║  Worker   : python -m broll.queue.worker                     ║${NC}"
echo -e "${GREEN}╚══════════════════════════════════════════════════════════════╝${NC}"
echo ""
