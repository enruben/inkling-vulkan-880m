#!/usr/bin/env bash
# Start llama-server with the best measured configuration (patched Vulkan build + bf16x model + GPU sampling).
# OpenAI-compatible API at http://$HOST:$PORT/v1, model alias "inkling-2-mini".
# Override with environment variables, e.g.  CTX=32768 PORT=8081 ./serve.sh
# Extra arguments are passed to llama-server.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
LLAMA_DIR="${LLAMA_DIR:-$HERE/llama.cpp}"
MODEL_DIR="${MODEL_DIR:-$HERE/models}"
MODEL="${MODEL:-$MODEL_DIR/Inkling-2-Mini-UD-Q4_K_XL-bf16x.gguf}"
MMPROJ="${MMPROJ-$MODEL_DIR/mmproj-F32.gguf}"   # vision projector; set MMPROJ= to skip it
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8080}"
CTX="${CTX:-65536}"
# GPU sampling (+2-3 % decode). Set BACKEND_SAMPLING=0 to use --spec-type (they crash together for now).
BS=(--backend-sampling); [ "${BACKEND_SAMPLING:-1}" = 0 ] && BS=()

# Recommended sampling for Inkling 2 (Unsloth / model card): temperature 1.0, no truncation.
SAMPLING=(--temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.0)

# 4 GiB Vulkan sub-allocation blocks: the 64K compute buffer fits in two large chunks (-2.1 GiB peak memory).
export GGML_VK_SUBALLOCATION_BLOCK_SIZE="${GGML_VK_SUBALLOCATION_BLOCK_SIZE:-4294967296}"
export LD_LIBRARY_PATH="$LLAMA_DIR/build/bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

[ -f "$MODEL" ] || { echo "model not found: $MODEL (run ./install.sh)" >&2; exit 1; }
mm=(); [ -n "$MMPROJ" ] && [ -f "$MMPROJ" ] && mm=(--mmproj "$MMPROJ")

exec "$LLAMA_DIR/build/bin/llama-server" \
  -m "$MODEL" "${mm[@]}" \
  --alias inkling-2-mini \
  --host "$HOST" --port "$PORT" \
  --jinja -c "$CTX" -ngl 99 -np 1 -fa auto \
  "${BS[@]}" \
  "${SAMPLING[@]}" \
  "$@"
