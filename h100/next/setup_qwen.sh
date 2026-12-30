#!/usr/bin/env bash
# Test 4, once: Qwen3-30B-A3B-Instruct-2507 (4-bit, 18.6 GB) and its draft model (0.4 GB). Needs test 3's setup (engine3, venv3).
set -euo pipefail
source "$(cd "$(dirname "$0")/.." && pwd)/env.sh"; cd "$HOME/cpu_gpu_test"; . venv3/bin/activate
FREE=$(df -BG --output=avail "$(readlink -f .)" | tail -1 | tr -dc 0-9); echo "free disk: $FREE GB"; [ "$FREE" -ge 40 ] || { echo "STOP: needs 40 GB of free disk (19 for the model, the rest stays free)"; exit 1; }
python3 - <<'PY'
import os
from huggingface_hub import HfApi, hf_hub_download, snapshot_download
M, D, T = "unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF", "lmsys/SGLang-EAGLE3-Qwen3-30B-A3B-Instruct-2507-SpecForge-Nex", "Qwen/Qwen3-30B-A3B-Instruct-2507"
p = hf_hub_download(M, "Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf", local_dir="hf/qwen_model")
if not os.path.exists("gguf/qwen3-30b-a3b-q4_k_m.gguf"): os.symlink(os.path.abspath(p), "gguf/qwen3-30b-a3b-q4_k_m.gguf")
snapshot_download(D, local_dir="hf/qwen_draft")
snapshot_download(T, local_dir="hf/qwen_target", allow_patterns=["*.json", "*.jinja", "*.txt"])
for r in (M, D, T): print("revision", r, HfApi().model_info(r).sha)
print("size", os.path.getsize(p))
PY
[ -f gguf/eagle3-qwen.gguf ] || { python3 engine3/convert_hf_to_gguf.py hf/qwen_draft --target-model-dir hf/qwen_target --outtype bf16 --outfile gguf/eagle3-qwen.tmp > convert_qwen.log 2>&1 && mv gguf/eagle3-qwen.tmp gguf/eagle3-qwen.gguf; } || { tail -20 convert_qwen.log; echo "STOP: converting the draft model failed"; exit 1; }
sha256sum gguf/qwen3-30b-a3b-q4_k_m.gguf gguf/eagle3-qwen.gguf; echo "SETUP FINISHED"
