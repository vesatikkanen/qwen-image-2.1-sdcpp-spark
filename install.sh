#!/usr/bin/env bash
# One-shot installer for Qwen-Image-2.1 Turbo on stable-diffusion.cpp sd-server (DGX Spark).
#
#   git clone https://github.com/vesatikkanen/qwen-image-2.1-sdcpp-spark.git
#   cd qwen-image-2.1-sdcpp-spark
#   ./install.sh              # download models, build the container image, start sd-server
#   ./install.sh --base       # also download the non-distilled checkpoint (SDCPP_VARIANT=base)
#   ./install.sh --no-start   # prepare everything but do not start the container
#
# What it does:
#   1. Checks the machine (Linux, Docker + Compose plugin, NVIDIA GPU, free disk).
#   2. Creates .env from .env.example with a random SDCPP_API_KEY (if .env is missing).
#   3. Downloads the Turbo diffusion model + text encoder + VAE into ./data/models with
#      resume + SHA-256 verification (~15.2 GB).
#   4. Builds the container image (CUDA 13.0.3, sd-server from the pinned commit, sm_121a).
#   5. Starts the container and waits until the model is loaded and the API answers.
#
# Safe to re-run: verified model files are skipped, partial downloads resume, Docker layer
# cache makes rebuilds fast. Override locations with SDCPP_DATA_DIR (see scripts/lib.sh).
set -euo pipefail

# shellcheck source=scripts/lib.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/scripts/lib.sh"

INSTALL_BASE="${SDCPP_INSTALL_BASE:-0}"
DO_START=1
DO_BUILD=1
for arg in "$@"; do
  case "$arg" in
    --base) INSTALL_BASE=1 ;;
    --no-start) DO_START=0 ;;
    --skip-build) DO_BUILD=0 ;;
    -h|--help) sed -n '2,20p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) printf 'Unknown argument: %s (supported: --base, --no-start, --skip-build, --help)\n' "$arg" >&2; exit 2 ;;
  esac
done

log()  { printf '\033[1;34m[install]\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m[install] WARNING:\033[0m %s\n' "$*" >&2; }
die()  { printf '\033[1;31m[install] ERROR:\033[0m %s\n' "$*" >&2; exit 1; }

need_cmd() { command -v "$1" >/dev/null 2>&1 || die "Required command '$1' not found. $2"; }

# ---------------------------------------------------------------------------
# 1. Preflight checks
# ---------------------------------------------------------------------------
log "Checking the machine..."
[[ "$(uname -s)" == "Linux" ]] || die "This installer targets Linux (DGX Spark). Detected: $(uname -s)"
[[ "$(uname -m)" == "aarch64" ]] || warn "Expected aarch64 (DGX Spark GB10), detected $(uname -m). The CUDA images exist for amd64 too, but this repo is tuned for the Spark."

need_cmd git "Install git (sudo apt-get install -y git)."
need_cmd curl "Install curl (sudo apt-get install -y curl)."
need_cmd sha256sum "Install coreutils."
need_cmd docker "Install Docker Engine and the Compose plugin: https://docs.docker.com/engine/install/ubuntu/"
docker compose version >/dev/null 2>&1 || die "The Docker Compose plugin is missing ('docker compose version' failed). Install docker-compose-plugin."

if command -v nvidia-smi >/dev/null 2>&1; then
  log "GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | head -n1 || echo 'nvidia-smi failed')"
else
  warn "nvidia-smi not found. sd-server needs the NVIDIA driver with CUDA 13 support; continuing anyway."
fi

# The container needs the NVIDIA Container Toolkit (nvidia runtime). Check that Docker can
# see at least one NVIDIA device; do not fail here, the build can still run without a GPU.
if ! docker info --format '{{json .Runtimes}}' 2>/dev/null | grep -q nvidia; then
  warn "Docker does not report an 'nvidia' runtime. Install the NVIDIA Container Toolkit (https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) or the container will not see the GPU."
fi

# Disk space: models ~15.2 GB + container image (~10-15 GB build cache + runtime image).
MODELS_DIR="$DATA_DIR/models"
mkdir -p "$MODELS_DIR"
AVAIL_KB=$(df -Pk "$REPO_DIR" | awk 'NR==2 {print $4}')
AVAIL_GB=$(( AVAIL_KB / 1024 / 1024 ))
log "Free disk space at $REPO_DIR: ${AVAIL_GB} GB"
if (( AVAIL_GB < 40 )); then
  warn "Less than 40 GB free. Models need ~15.2 GB and the Docker build needs ~15-20 GB. Set SDCPP_DATA_DIR to another disk or free space."
fi

# ---------------------------------------------------------------------------
# 2. .env with a generated API key
# ---------------------------------------------------------------------------
ENV_FILE="$REPO_DIR/.env"
if [[ -f "$ENV_FILE" ]]; then
  log ".env already exists (keeping it)."
else
  log "Creating .env from .env.example ..."
  cp "$REPO_DIR/.env.example" "$ENV_FILE"
  if command -v openssl >/dev/null 2>&1; then
    API_KEY="$(openssl rand -hex 32)"
  else
    API_KEY="$(head -c 32 /dev/urandom | od -An -tx1 | tr -d ' \n')"
  fi
  # Replace the placeholder line in place (portable sed -i).
  sed -i "s|^SDCPP_API_KEY=.*|SDCPP_API_KEY=${API_KEY}|" "$ENV_FILE"
  chmod 600 "$ENV_FILE"
  log "Generated SDCPP_API_KEY in .env. The LLM gateway needs the same value in its QSPARK03_SDCPP_API_KEY."
fi

# ---------------------------------------------------------------------------
# 3. Model files (resume + SHA-256 verification)
# ---------------------------------------------------------------------------
sha256_of() { sha256sum "$1" | awk '{print $1}'; }

download_model() {
  local rel_path="$1" expected_sha="$2" expected_size="$3"
  local dest="$MODELS_DIR/$rel_path"
  local url="$HF_BASE_URL/$MODEL_REPO/resolve/main/$rel_path"
  mkdir -p "$(dirname "$dest")"

  if [[ -f "$dest" ]]; then
    local size
    size=$(stat -c %s "$dest")
    if [[ "$size" == "$expected_size" ]] && [[ "$(sha256_of "$dest")" == "$expected_sha" ]]; then
      log "Model $rel_path already downloaded and verified (skipping)."
      return 0
    fi
    if [[ "$size" -gt "$expected_size" ]]; then
      warn "$rel_path has unexpected size $size; re-downloading."
      rm -f "$dest"
    fi
  fi

  log "Downloading $rel_path ($(( expected_size / 1024 / 1024 )) MB) ..."
  # -C - resumes a partial download; --retry survives flaky links.
  curl -fL --retry 5 --retry-delay 5 -C - -o "$dest" "$url" || {
    warn "Download of $rel_path failed. Re-run ./install.sh to resume."
    return 1
  }

  local size
  size=$(stat -c %s "$dest")
  if [[ "$size" != "$expected_size" ]]; then
    warn "$rel_path size mismatch (got $size, expected $expected_size). Re-run ./install.sh to resume."
    return 1
  fi
  log "Verifying SHA-256 of $rel_path ..."
  local actual
  actual="$(sha256_of "$dest")"
  if [[ "$actual" != "$expected_sha" ]]; then
    warn "$rel_path checksum mismatch (got $actual). Deleting the corrupt file; re-run ./install.sh."
    rm -f "$dest"
    return 1
  fi
  log "OK: $rel_path"
}

FAILED=0
for entry in "${MODEL_FILES[@]}"; do
  IFS='|' read -r rel_path sha size <<< "$entry"
  download_model "$rel_path" "$sha" "$size" || FAILED=1
done
if [[ "$INSTALL_BASE" == "1" ]]; then
  log "Base checkpoint requested: downloading the non-distilled diffusion model."
  for entry in "${BASE_MODEL_FILES[@]}"; do
    IFS='|' read -r rel_path sha size <<< "$entry"
    download_model "$rel_path" "$sha" "$size" || FAILED=1
  done
fi
if (( FAILED )); then
  die "Some model downloads did not finish. Re-run ./install.sh (finished files are skipped, partial files resume)."
fi

mkdir -p "$DATA_DIR/runtime"

# ---------------------------------------------------------------------------
# 4. Container image
# ---------------------------------------------------------------------------
cd "$REPO_DIR"
if [[ "$DO_BUILD" == "1" ]]; then
  log "Building the sd-server container image (first build compiles ggml + sd.cpp for sm_${CUDA_ARCHITECTURES}; this takes a while) ..."
  docker compose build
else
  log "Skipping image build (--skip-build)."
fi

# ---------------------------------------------------------------------------
# 5. Start and wait for the model to load
# ---------------------------------------------------------------------------
if [[ "$DO_START" != "1" ]]; then
  log "Installation complete (container not started)."
  log "Start it with:  docker compose up -d"
  exit 0
fi

log "Starting sd-server ..."
docker compose up -d

# Read the published port from .env (default 8368).
PUBLISH_PORT="$(grep -E '^SDCPP_PUBLISH_PORT=' "$ENV_FILE" | tail -n1 | cut -d= -f2 | tr -d '[:space:]')"
PUBLISH_PORT="${PUBLISH_PORT:-8368}"

log "Waiting for sd-server to load the model on http://127.0.0.1:${PUBLISH_PORT} (up to 10 minutes on first start) ..."
UP=0
for _ in $(seq 1 600); do
  if curl -fsS -o /dev/null "http://127.0.0.1:${PUBLISH_PORT}/" 2>/dev/null; then
    UP=1
    break
  fi
  if ! docker compose ps --status running --quiet 2>/dev/null | grep -q .; then
    echo
    docker compose logs --tail 60 >&2 || true
    die "Container exited during startup. See the log above."
  fi
  sleep 1
done
if (( UP )); then
  log "sd-server is up and the model is loaded."
else
  log "Still loading after 600 s; check the log with: docker compose logs -f"
fi

echo
docker compose ps || true
echo
log "Installation complete."
log "Smoke test:   python3 scripts/benchmark.py --url http://127.0.0.1:${PUBLISH_PORT} --api-key \"\$(grep '^SDCPP_API_KEY=' .env | cut -d= -f2)\""
log "Gateway:      set QSPARK03_SDCPP_API_KEY in the LLM gateway .env to the same SDCPP_API_KEY."
if [[ "$INSTALL_BASE" != "1" ]]; then
  log "Optional: ./install.sh --base downloads the non-distilled checkpoint (~7.3 GB) for SDCPP_VARIANT=base."
fi
