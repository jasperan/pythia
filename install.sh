#!/usr/bin/env bash
# Starts Pythia with everything it needs in Docker.
#
#   ./install.sh          web app, Oracle, SearXNG and Ollama
#   ./install.sh --dev    Oracle and SearXNG only, with Pythia installed into .venv for hacking
#
# Safe to run again: it keeps an existing .env and existing data.
set -euo pipefail
cd "$(dirname "$0")"

say() { printf '%s\n' "$*"; }
die() { printf 'error: %s\n' "$*" >&2; exit 1; }

command -v docker >/dev/null || die "Docker is required: https://docs.docker.com/get-docker/"
docker compose version >/dev/null 2>&1 || die "Docker Compose v2 is required: https://docs.docker.com/compose/install/"
docker info >/dev/null 2>&1 || die "Docker is installed but this user cannot reach it. Is it running?"

random() { od -An -N"$1" -tx1 /dev/urandom | tr -d ' \n'; }

if [ ! -f .env ]; then
  (umask 077; printf 'PYTHIA_ORACLE_PASSWORD=Py_%s\nPYTHIA_SEARXNG_SECRET=%s\n' "$(random 10)" "$(random 32)" > .env)
  say "Wrote .env with new secrets."
fi

if [ -n "${PYTHIA_OLLAMA_MODEL:-}" ] && ! grep -q '^PYTHIA_OLLAMA_MODEL=' .env; then
  # Kept, so that a later `docker compose up` uses the same model
  printf 'PYTHIA_OLLAMA_MODEL=%s\n' "$PYTHIA_OLLAMA_MODEL" >> .env
fi

if [ "${1:-}" = "--dev" ]; then
  command -v uv >/dev/null || die "--dev uses uv: https://docs.astral.sh/uv/getting-started/installation/"
  docker compose up -d --wait
  uv sync --extra dev
  say ""
  say "Oracle and SearXNG are running. Next:"
  say "  set -a; . ./.env; set +a"
  say "  uv run pythia doctor"
  say "  uv run pythia serve"
  exit 0
fi

files=(-f docker-compose.yml)
# Asking a container is the only reliable test: a driver on the host does not mean Docker can use it.
if command -v nvidia-smi >/dev/null 2>&1 &&
  docker run --rm --gpus all --entrypoint nvidia-smi ollama/ollama:0.40.26 -L >/dev/null 2>&1; then
  say "Found an NVIDIA GPU, Ollama will use it."
  files+=(-f docker-compose.gpu.yml)
else
  say "No NVIDIA GPU that Docker can use, so the model runs on the CPU. Expect minutes, not seconds."
fi

say "Starting. The first run downloads several gigabytes, so this can take a while."
docker compose "${files[@]}" --profile app up -d --build --wait-timeout 1800 pythia
for _ in $(seq 60); do
  curl -fsS http://localhost:8900/health >/dev/null 2>&1 && { say ""; say "Pythia is ready: http://localhost:8900"; exit 0; }
  sleep 2
done
die "Pythia did not come up. See: docker compose logs pythia"
