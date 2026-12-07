#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f .env ] || cp .env.example .env

ls data/*.npz >/dev/null 2>&1 || {
  echo "data/ has no frames; generate them first: python scripts/generate_dataset.py" >&2
  exit 1
}

docker compose up -d --build

echo "Waiting for web-master..."
ready=0
for _ in $(seq 1 60); do
  if curl -fs localhost:8080/health >/dev/null; then ready=1; break; fi
  sleep 2
done
[ "$ready" = 1 ] || { echo "web-master is not healthy; see: docker compose logs web-master" >&2; exit 1; }

PY="$(command -v python3 || command -v python || true)"
[ -n "$PY" ] || { echo "python is required to run scripts/demo.py" >&2; exit 1; }
"$PY" scripts/demo.py "$@"
