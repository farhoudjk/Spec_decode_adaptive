#!/usr/bin/env bash
# Test 5, once: gpt-oss-120b (4-bit, 63.4 GB) and its draft model (1.8 GB). Needs test 3's setup. Delete the other models first (Farhoud's rule).
set -euo pipefail
source "$(cd "$(dirname "$0")/.." && pwd)/env.sh"; cd "$HOME/cpu_gpu_test"; . venv3/bin/activate
FREE=$(df -BG --output=avail "$(readlink -f gguf)" | tail -1 | tr -dc 0-9); echo "free disk: $FREE GB"; [ -f gguf/eagle3-120b.gguf ] || [ "$FREE" -ge 84 ] || { echo "STOP: needs 84 GB of free disk (68 for the model, 15 stay free)"; exit 1; }
RAM=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo); echo "free RAM: $RAM GiB"; [ "$RAM" -ge 58 ] || { echo "STOP: needs 58 GiB of free RAM"; exit 1; }
python3 - <<'PY'
import os
from huggingface_hub import HfApi, hf_hub_download, snapshot_download
M, D, T = "ggml-org/gpt-oss-120b-GGUF", "lmsys/EAGLE3-gpt-oss-120b-bf16", "openai/gpt-oss-120b"
p = hf_hub_download(M, "gpt-oss-120b-MXFP4.gguf", local_dir="hf/model_120b")
if not os.path.exists("gguf/gpt-oss-120b.gguf"): os.symlink(os.path.abspath(p), "gguf/gpt-oss-120b.gguf")
snapshot_download(D, local_dir="hf/draft_120b")
snapshot_download(T, local_dir="hf/target_120b", allow_patterns=["*.json", "*.jinja", "*.txt"], ignore_patterns=["original/*", "metal/*"])
for r in (M, D, T): print("revision", r, HfApi().model_info(r).sha)
print("size", os.path.getsize(p))
PY
[ -f gguf/eagle3-120b.gguf ] || { python3 engine3/convert_hf_to_gguf.py hf/draft_120b --target-model-dir hf/target_120b --outtype bf16 --outfile gguf/eagle3-120b.tmp > convert_120b.log 2>&1 && mv gguf/eagle3-120b.tmp gguf/eagle3-120b.gguf; } || { tail -20 convert_120b.log; echo "STOP: converting the draft model failed"; exit 1; }
sha256sum gguf/gpt-oss-120b.gguf gguf/eagle3-120b.gguf; echo "SETUP FINISHED"
