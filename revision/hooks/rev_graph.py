"""Pass time with CUDA graphs on or off, with routing limited to M experts by a mask that also works inside a graph.
$REV_GRAPH.ctl holds "M queued": queued=1 keeps the GPU busy while the CPU issues the pass, so the time is GPU work only.
One line per decode or verify pass: M, queued, requests, tokens, graph used, ms from start to end on the GPU stream."""
import json
import os

import torch

_mask, _pending, _w = {}, [], None


def _limit(layer, logits):
    if layer not in _mask:
        _mask[layer] = torch.zeros(logits.shape[-1], device=logits.device)
    return logits + _mask[layer].to(logits.dtype)


def _runner(module):
    original = module.ModelRunner.forward

    def forward(self, fb, *args, **kwargs):
        global _w
        if self.is_draft_worker or torch.cuda.is_current_stream_capturing() or not _mask:
            return original(self, fb, *args, **kwargs)
        small = fb.forward_mode.is_target_verify() or fb.forward_mode.is_decode()
        try:
            M, queued = (int(x) for x in open(os.environ["REV_GRAPH"] + ".ctl").read().split())
        except (OSError, ValueError):
            M, queued, small = 0, 0, False
        for m in _mask.values():
            m.zero_()
            if small and M:
                m[M:] = float("-inf")
        if not small:
            return original(self, fb, *args, **kwargs)
        torch.cuda.synchronize()
        if queued:
            if _w is None:
                _w = torch.ones(2048, 2048, device=fb.input_ids.device, dtype=torch.float16) / 2048
            for _ in range(300):
                _w = _w @ _w
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        out = original(self, fb, *args, **kwargs)
        b.record()
        clean = int(not a.query())
        b.synchronize()
        with open(os.environ["REV_GRAPH"], "a") as f:
            f.write(json.dumps({"M": M, "queued": queued, "clean": clean, "n": len(fb.req_pool_indices), "tokens": len(fb.input_ids),
                                "graph": bool(out.can_run_graph), "ms": a.elapsed_time(b)}) + "\n")
        return out

    module.ModelRunner.forward = forward


def install(module):
    if module.__name__.endswith("model_runner"):
        return _runner(module)
    init = module.GptOssSparseMoeBlock.__init__

    def __init__(self, *args, **kwargs):
        init(self, *args, **kwargs)
        self.topk.register_forward_pre_hook(lambda mod, a: (a[0], _limit(self.layer_id, a[1])) + tuple(a[2:]))

    module.GptOssSparseMoeBlock.__init__ = __init__
