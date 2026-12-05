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
# GPU sampling (+2-3 % decode). Works with --spec-type since patch 0026; BACKEND_SAMPLING=0 samples on the CPU.
BS=(--backend-sampling); [ "${BACKEND_SAMPLING:-1}" = 0 ] && BS=()

# KV_TURBO (opt-in, LOSSY): quantized KV cache for long contexts. Off by default, so the default stays lossless.
#   KV_TURBO=1 (or q8): q8_0 K and V -> decode +7 % at 48K, -2.3 GiB, prefill -4..-5 %, mean KLD 0.003
#   KV_TURBO=q4:        q4_0 K and V -> more memory saved, more loss; see README "KV turbo"
# FP8 KV (f8_e4m3) aborts on Vulkan (llama.cpp #32315): not offered.
FA=(-fa auto); KV=()
case "${KV_TURBO:-0}" in
  0|"") ;;
  1|q8) KV=(-ctk q8_0 -ctv q8_0); FA=(-fa on) ;;
  q4)   KV=(-ctk q4_0 -ctv q4_0); FA=(-fa on) ;;
  *) echo "KV_TURBO must be 0, 1, q8 or q4 (got: $KV_TURBO)" >&2; exit 1 ;;
esac
[ ${#KV[@]} -gt 0 ] && echo "serve.sh: KV_TURBO=$KV_TURBO: quantized KV cache (${KV[1]}), output is NOT lossless" >&2

# Prompt batch of 2048 tokens: prefill +10 % at 16K and 48K for +1.8 GiB; no loss (README "Results").
# UBATCH=512 gives the llama.cpp default.
UB=(-b "${UBATCH:-2048}" -ub "${UBATCH:-2048}")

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
  --jinja -c "$CTX" -ngl 99 -np 1 "${FA[@]}" "${UB[@]}" \
  "${KV[@]}" \
  "${BS[@]}" \
  "${SAMPLING[@]}" \
  "$@"
