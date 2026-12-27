"""One JSON line per model forward (target and draft): tokens, GPU ms, distinct experts per layer.
Never synchronizes the GPU: results are collected once their CUDA events have completed."""
import collections
import json
import os
import time

import torch

_pending = collections.deque()
_file = None


def distinct_per_layer(topk):
    """topk: integer tensor (tokens, layers, k), -1 = empty. Returns distinct expert count per layer."""
    out = []
    for layer in range(topk.shape[1]):
        ids = topk[:, layer, :]
        out.append(int(torch.unique(ids[ids >= 0]).numel()))
    return out


def _drain():
    global _file
    while _pending and _pending[0][3].query():
        rec, start, end, _, host = _pending.popleft()
        rec["gpu_ms"] = start.elapsed_time(end)
        if host is not None:
            rec["experts_per_layer"] = distinct_per_layer(host)
        if _file is None:
            _file = open(f"{os.environ['REV_TRACE_OUT']}.{os.getpid()}", "a", buffering=1)
        _file.write(json.dumps(rec) + "\n")


def install(module):
    original = module.ModelRunner.forward

    def forward(self, forward_batch, *args, **kwargs):
        if torch.cuda.is_current_stream_capturing():  # events cannot be used while a CUDA graph is recorded
            return original(self, forward_batch, *args, **kwargs)
        start, end, done = (torch.cuda.Event(enable_timing=True) for _ in range(3))
        wall = time.time()
        start.record()
        output = original(self, forward_batch, *args, **kwargs)
        end.record()
        ids = forward_batch.input_ids
        rec = {"t": wall, "role": "draft" if self.is_draft_worker else "target",
               "mode": forward_batch.forward_mode.name,
               "tokens": None if ids is None else int(ids.shape[0]),
               "requests": int(forward_batch.batch_size)}
        host = None
        captured = getattr(output, "routed_experts_output", None)
        if captured is not None and forward_batch.forward_mode.is_target_verify():
            gpu = captured.topk
            host = torch.empty(gpu.shape, dtype=gpu.dtype, pin_memory=True)
            host.copy_(gpu, non_blocking=True)
        done.record()
        _pending.append((rec, start, end, done, host))
        _drain()
        return output

    module.ModelRunner.forward = forward
