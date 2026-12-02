#!/usr/bin/env bash
# Build the patched llama.cpp (Vulkan) and prepare the lossless bf16x model for Inkling 2 Mini.
#
#   ./install.sh                 # everything: build + download + convert
#   SKIP_MODEL=1 ./install.sh    # build only
#   MODEL_DIR=/data/models ./install.sh
#
# Needs: git, cmake, a C++17 compiler, Vulkan headers + loader, glslc (shaderc), python3 with venv, curl.
# The converter dependencies (gguf-py, numpy) go into a private virtualenv (.venv), not into the system.
# Disk: ~6 GB for the build, ~19 GB for the downloads, ~18 GB more for the converted model.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
LLAMA_DIR="${LLAMA_DIR:-$HERE/llama.cpp}"
MODEL_DIR="${MODEL_DIR:-$HERE/models}"
BASE_COMMIT=8d60873dfb8619f2b5ed31adfbab07cccb40db5c   # llama.cpp master, 2026-11-22
HF=https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/main
MODEL=Inkling-2-Mini-UD-Q4_K_XL.gguf
MODEL_SHA=e64276656f072e9b2197a61723667cbdb71da66a716ffd966e572c21088f3cd3
MMPROJ=mmproj-F32.gguf
MMPROJ_SHA=fa6f2478812f33876e279b6fe8e9f00ea5ff4e9db40868c98c0a39277a439e25

say() { printf '\n==> %s\n' "$*"; }
die() { printf 'error: %s\n' "$*" >&2; exit 1; }

say "Checking tools"
missing=()
for t in git cmake c++ glslc python3 curl sha256sum; do command -v "$t" >/dev/null || missing+=("$t"); done
python3 -m venv --help >/dev/null 2>&1 || missing+=("python3-venv")
if [ ${#missing[@]} -gt 0 ]; then
  echo "Missing: ${missing[*]}"
  echo "  Fedora: sudo dnf install git cmake gcc-c++ vulkan-headers vulkan-loader-devel glslc python3 curl"
  echo "  Ubuntu: sudo apt install git cmake g++ libvulkan-dev glslc python3-venv curl"
  exit 1
fi
command -v vulkaninfo >/dev/null && vulkaninfo --summary 2>/dev/null | grep -E "deviceName|driverName" | head -4 || true

say "Fetching llama.cpp at $BASE_COMMIT"
if [ ! -d "$LLAMA_DIR/.git" ]; then
  git clone --filter=blob:none https://github.com/ggml-org/llama.cpp "$LLAMA_DIR"
fi
cd "$LLAMA_DIR"
PATCH_COUNT=$(ls "$HERE"/patches/*.patch | wc -l)
if git rev-parse -q --verify refs/heads/inkling-vulkan-880m >/dev/null; then
  applied=$(git rev-list --count "$BASE_COMMIT..inkling-vulkan-880m")
  if [ "$applied" != "$PATCH_COUNT" ]; then
    die "branch inkling-vulkan-880m has $applied commits over BASE_COMMIT, expected $PATCH_COUNT. It is probably a leftover of a failed run: delete it with 'git branch -D inkling-vulkan-880m' and re-run."
  fi
  echo "Branch inkling-vulkan-880m already exists with all $PATCH_COUNT patches: skipping the patch step."
else
  git fetch -q origin "$BASE_COMMIT" 2>/dev/null || true
  git -c advice.detachedHead=false checkout -q "$BASE_COMMIT"
  say "Applying $PATCH_COUNT patches"
  # Create the branch only after every patch applied: a failed run must not leave
  # an empty branch behind, or the next run would skip the patch step and build unpatched.
  git -c user.name=installer -c user.email=installer@localhost am -q --committer-date-is-author-date "$HERE"/patches/*.patch \
    || { git am --abort; die "a patch did not apply"; }
  git checkout -q -b inkling-vulkan-880m
fi

say "Building (Vulkan, Release)"
cmake -S . -B build -DGGML_VULKAN=ON -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DGGML_NATIVE=ON -DLLAMA_CURL=OFF >/dev/null
cmake --build build --target llama-server llama-cli llama-bench -j "$(nproc)"

[ "${SKIP_MODEL:-0}" = 1 ] && { say "Done (SKIP_MODEL=1). Binaries in $LLAMA_DIR/build/bin"; exit 0; }

mkdir -p "$MODEL_DIR"
fetch() {  # fetch FILE SHA256
  local f="$MODEL_DIR/$1"
  if [ -f "$f.ok" ]; then echo "$1: already verified"; return; fi
  if [ -f "$f" ] && echo "$2  $f" | sha256sum -c --quiet - 2>/dev/null; then touch "$f.ok"; echo "$1: present and verified"; return; fi
  say "Downloading $1"
  curl -fL -C - --retry 5 -o "$f" "$HF/$1"
  echo "Verifying sha256 of $1"
  if echo "$2  $f" | sha256sum -c -; then
    touch "$f.ok"
  else
    rm -f "$f"  # drop the corrupt file: a retry must start clean, not resume it
    die "sha256 mismatch on $1 (the corrupt download was removed; re-run to fetch it again)"
  fi
}
fetch "$MODEL" "$MODEL_SHA"
fetch "$MMPROJ" "$MMPROJ_SHA"

OUT="$MODEL_DIR/${MODEL%.gguf}-bf16x.gguf"
if [ ! -f "$OUT" ]; then
  if [ ! -x "$HERE/.venv/bin/python" ]; then
    say "Creating a virtualenv for the converter (gguf-py, numpy)"
    python3 -m venv "$HERE/.venv"
    "$HERE/.venv/bin/pip" install -q "$LLAMA_DIR/gguf-py"   # gguf + numpy, tqdm, pyyaml, requests
  fi
  say "Converting to bf16x (lossless: exact F32 weights stored as BF16)"
  GGUF_PY="$LLAMA_DIR/gguf-py" "$HERE/.venv/bin/python" "$HERE/tools/gguf_bf16_exact.py" "$MODEL_DIR/$MODEL" "$OUT.tmp"
  mv "$OUT.tmp" "$OUT"
fi
[ "${KEEP_ORIGINAL:-1}" = 0 ] && rm -f "$MODEL_DIR/$MODEL" "$MODEL_DIR/$MODEL.ok"

say "Done. Start the server with: $HERE/serve.sh"
