"""Loaded at interpreter start in every SGLang process (via PYTHONPATH).
Patches SGLang modules right after they are imported. Does nothing unless a REV_* variable is set."""
import importlib.abc
import importlib.machinery
import os
import sys

_TARGETS = {}
if os.environ.get("REV_TRACE_OUT"):
    _TARGETS["sglang.srt.model_executor.model_runner"] = "rev_trace"
if os.environ.get("REV_BENCH_OUT"):
    _TARGETS["sglang.srt.models.gpt_oss"] = "rev_bench"
    _TARGETS["sglang.srt.models.qwen3_moe"] = "rev_bench"
if os.environ.get("REV_TREE_OUT"):
    for _name in ("model_executor.model_runner", "speculative.eagle_worker_common", "speculative.eagle_worker_v2",
                  "managers.scheduler"):
        _TARGETS["sglang.srt." + _name] = "rev_tree"


if os.environ.get("REV_MERGE_OUT"):
    _TARGETS["sglang.srt.model_executor.model_runner"] = "rev_merge"


if os.environ.get("REV_CHEAP"):  # on top of REV_TREE_OUT
    for _name in ("model_executor.model_runner", "speculative.eagle_worker_v2", "models.gpt_oss"):
        _TARGETS["sglang.srt." + _name] = "rev_cheap"


if os.environ.get("REV_FIXED"):  # on top of REV_TREE_OUT
    for _name in ("model_executor.model_runner", "speculative.eagle_worker_v2", "models.gpt_oss"):
        _TARGETS["sglang.srt." + _name] = "rev_fixed"


if os.environ.get("REV_NATIVE"):  # on top of REV_TREE_OUT
    for _name in ("model_executor.model_runner", "speculative.eagle_worker_v2", "models.gpt_oss"):
        _TARGETS["sglang.srt." + _name] = "rev_native"


if os.environ.get("REV_MARLIN"):
    _TARGETS["sglang.srt.layers.quantization.mxfp4"] = "rev_marlin"


if os.environ.get("REV_GRAPH"):
    _TARGETS["sglang.srt.model_executor.model_runner"] = _TARGETS["sglang.srt.models.gpt_oss"] = "rev_graph"


class _Patcher(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name not in _TARGETS:
            return None
        spec = importlib.machinery.PathFinder.find_spec(name, path)
        if spec is None or spec.loader is None:
            return None
        run = spec.loader.exec_module

        def exec_module(module):
            run(module)
            __import__(_TARGETS[name]).install(module)
            print(f"[rev] patched {name}", file=sys.stderr, flush=True)

        spec.loader.exec_module = exec_module
        return spec


if _TARGETS:
    sys.meta_path.insert(0, _Patcher())
