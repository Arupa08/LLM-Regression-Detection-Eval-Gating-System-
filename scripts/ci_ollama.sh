#!/usr/bin/env bash
# Start a pinned Ollama server in Docker and pull every Ollama model the given configs use.
#   scripts/ci_ollama.sh config/models.yaml [.base/config/models.yaml] [config/judge.yaml]
# Models live in $OLLAMA_MODELS_DIR (default ~/.ollama) so CI can cache them between runs.
set -euo pipefail

IMAGE=${OLLAMA_IMAGE:-ollama/ollama:0.12.6}
MODELS_DIR=${OLLAMA_MODELS_DIR:-$HOME/.ollama}
mkdir -p "$MODELS_DIR"

if ! curl -sf http://localhost:11434/api/version >/dev/null 2>&1; then
  docker run -d --name ollama -p 11434:11434 -v "$MODELS_DIR:/root/.ollama" "$IMAGE" >/dev/null
  for _ in $(seq 1 60); do
    curl -sf http://localhost:11434/api/version >/dev/null 2>&1 && break
    sleep 1
  done
fi
echo "ollama $(curl -sf http://localhost:11434/api/version)"

yaml_value() {  # yaml_value <key> <file>: first top-level scalar, comments stripped
  sed -n "s/^$1:[[:space:]]*\([^[:space:]#]*\).*/\1/p" "$2" | head -1
}

for cfg in "$@"; do
  [ -f "$cfg" ] || continue
  provider=$(yaml_value provider "$cfg")
  [ "${provider:-ollama}" = "ollama" ] || { echo "skip $cfg (provider=$provider)"; continue; }
  for key in app_model model; do
    m=$(yaml_value "$key" "$cfg")
    if [ -n "$m" ]; then
      echo "pull $m ($cfg)"
      if command -v ollama >/dev/null 2>&1 && [ -z "$(docker ps -q -f name=^ollama$)" ]; then
        ollama pull "$m" || echo "::warning::could not pull $m (from $cfg)"
      else
        docker exec ollama ollama pull "$m" || echo "::warning::could not pull $m (from $cfg)"
      fi
    fi
  done
done
