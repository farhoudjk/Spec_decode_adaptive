#!/bin/bash
# Fresh A40 pod. Run from the repo root:  bash revision/setup_a40.sh   (ROOT=/workspace by default)
set -e
ROOT="${ROOT:-/workspace}"
export HF_HOME="$ROOT/hf_cache"
python3 -m venv "$ROOT/venv"
. "$ROOT/venv/bin/activate"
pip install -q --upgrade pip wheel
pip install "sglang[all]==0.5.17" ninja
python3 - <<PY
import json, os, shutil
from huggingface_hub import snapshot_download
snapshot_download("openai/gpt-oss-20b", allow_patterns=["*.safetensors", "*.json", "*.jinja", "*.txt"])
src = snapshot_download("nebius/EAGLE3-gpt-oss-20b")
dst = "$ROOT/eagle3-gptoss-20b-sglang"
os.makedirs(dst, exist_ok=True)
shutil.copyfile(f"{src}/model.safetensors", f"{dst}/model.safetensors")
config = json.load(open(f"{src}/config.json"))
config["architectures"] = ["LlamaForCausalLMEagle3"]
json.dump(config, open(f"{dst}/config.json", "w"), indent=2)
PY
CUDA_DIR=$(ls -d "$ROOT"/venv/lib/python3*/site-packages/nvidia/cu* 2>/dev/null | head -1)
# The pip CUDA package has no unversioned libcudart.so, which SGLang's JIT kernels link against (-lcudart).
mkdir -p "$ROOT/cudalink"
ln -sf "$(ls "$CUDA_DIR"/lib/libcudart.so.* | head -1)" "$ROOT/cudalink/libcudart.so"
cat > "$ROOT/env.sh" <<ENV
. $ROOT/venv/bin/activate
export HF_HOME=$ROOT/hf_cache
export GPTOSS_DRAFT_PATH=$ROOT/eagle3-gptoss-20b-sglang
export CUDA_HOME=$CUDA_DIR
export PATH=$CUDA_DIR/bin:\$PATH
export LIBRARY_PATH=$ROOT/cudalink:\$LIBRARY_PATH
export FLASHINFER_EXTRA_CUDAFLAGS="-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK"
ENV
echo "Done. Next: source $ROOT/env.sh"
