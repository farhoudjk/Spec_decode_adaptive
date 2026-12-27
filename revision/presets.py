"""Model presets for run_tree.py. draft: local path or HF id of an EAGLE3 head in SGLang format."""
import os

PRESETS = {
    "gptoss": dict(model="openai/gpt-oss-20b", draft=os.environ.get("GPTOSS_DRAFT_PATH", ""), mem="0.965",
                   args=[], experts=32, top_k=4, layers=24),
    # 31 GB, fits an A40: real Qwen routing, but not the bf16 kernel's timing
    "qwen-fp8": dict(model="Qwen/Qwen3-30B-A3B-Instruct-2507-FP8", mem="0.90",
                     draft="lmsys/SGLang-EAGLE3-Qwen3-30B-A3B-Instruct-2507-SpecForge-Nex",
                     args=[], experts=128, top_k=8, layers=48),
    "qwen": dict(model="Qwen/Qwen3-30B-A3B-Instruct-2507", mem="0.90",  # 61 GB: needs an 80 GB GPU
                 draft="lmsys/SGLang-EAGLE3-Qwen3-30B-A3B-Instruct-2507-SpecForge-Nex",
                 args=["--dtype", "bfloat16"], experts=128, top_k=8, layers=48),
}
