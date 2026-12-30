#!/usr/bin/env bash
# Test 3, once: engine with the balanced switch, model, draft model. Needs Farhoud's yes for the downloads (about 13 GB) first.
set -euo pipefail
SRC="$(cd "$(dirname "$0")" && pwd)"; B="$HOME/cpu_gpu_test"; cd "$B"; export PATH="/usr/local/cuda/bin:$PATH"
echo "free disk: $(df -BG --output=avail . | tail -1)"; [ "$(df -BG --output=avail . | tail -1 | tr -dc 0-9)" -ge 45 ] || { echo "STOP: needs 45 GB of free disk"; exit 1; }
[ -d engine3 ] || { git clone -q --no-hardlinks llama.cpp engine3; git -C engine3 checkout -q "$(git -C llama.cpp rev-parse HEAD)"; git -C engine3 apply "$SRC/engine.patch"; }
[ "$(git -C engine3 rev-parse --short=7 HEAD)" = a730967 ] && [ "$(git -C engine3 diff --stat | tail -1 | grep -c '2 files changed')" = 1 ] || { echo "STOP: engine source is not a730967 plus the patch"; exit 1; }
cmake -S engine3 -B engine3/build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=native -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_APP=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_OPENSSL=OFF > engine3.log 2>&1 || { tail -30 engine3.log; echo "STOP: configuring failed"; exit 1; }
cmake --build engine3/build --target llama-server -j "$(nproc)" >> engine3.log 2>&1 || { grep -iE "error" engine3.log | head -20; tail -15 engine3.log; echo "STOP: building failed"; exit 1; }
[ -d venv3 ] || python3 -m venv venv3; . venv3/bin/activate
pip install -q --upgrade pip; pip install -q torch --index-url https://download.pytorch.org/whl/cpu; pip install -q transformers safetensors sentencepiece numpy huggingface_hub ./engine3/gguf-py
mkdir -p gguf hf
python3 - <<'PY'
import os, shutil
from huggingface_hub import list_repo_files, hf_hub_download, snapshot_download
files = [f for f in list_repo_files("ggml-org/gpt-oss-20b-GGUF") if f.lower().endswith(".gguf")]
main = [f for f in files if "mxfp4" in f.lower()] or files
assert len(main) == 1, f"which file is the native 4-bit model? {files}"
p = hf_hub_download("ggml-org/gpt-oss-20b-GGUF", main[0], local_dir="hf/model")
if not os.path.exists("gguf/gpt-oss-20b.gguf"): os.symlink(os.path.abspath(p), "gguf/gpt-oss-20b.gguf")
print("model file:", main[0], os.path.getsize(p))
snapshot_download("nebius/EAGLE3-gpt-oss-20b", local_dir="hf/draft")
snapshot_download("openai/gpt-oss-20b", local_dir="hf/target", allow_patterns=["*.json", "*.jinja", "*.txt"], ignore_patterns=["original/*", "metal/*"])
PY
[ -f gguf/eagle3-20b.gguf ] || python3 engine3/convert_hf_to_gguf.py hf/draft --target-model-dir hf/target --outtype bf16 --outfile gguf/eagle3-20b.gguf > convert3.log 2>&1 || { tail -20 convert3.log; echo "STOP: converting the draft model failed"; exit 1; }
sha256sum gguf/*.gguf | tee gguf/SHA256SUMS; echo "SETUP FINISHED"
echo "Now: export LLAMA_SERVER=$B/engine3/build/bin/llama-server GGUF=$B/gguf"
