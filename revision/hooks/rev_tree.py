"""Full verify trace: one pickled record per speculative step, for every verified token:
request id, token id, tree links, cumulative draft probability, accepted path, expert IDs per layer.
Also GPU ms of the verify pass and of the whole step (draft + verify + draft extend), and the waiting queue.
Works for any MoE model that SGLang's routed-experts capturer supports. Never synchronizes the GPU."""
import collections
import os
import pickle
import time

import torch

_SHIFT, _SCALE = 1 << 20, 10 ** 9  # cumulative draft score is packed above the 20-bit tree index
_pending, _seen = collections.deque(), set()
_cur, _sched, _file, _step = None, None, None, 0


def _host(x, dtype=None):
    x = x.detach()
    if dtype is not None:
        x = x.to(dtype)
    out = torch.empty(x.shape, dtype=x.dtype, pin_memory=True)
    out.copy_(x, non_blocking=True)
    return out


def _write(obj):
    global _file
    if _file is None:
        _file = open(f"{os.environ['REV_TREE_OUT']}.{os.getpid()}", "ab")
    pickle.dump(obj, _file, protocol=4)
    _file.flush()


def _drain():
    while _pending and _pending[0][1].query():
        rec, _, ev, tensors = _pending.popleft()
        rec["step_ms"] = ev["s0"].elapsed_time(ev["s1"])
        rec["verify_ms"] = ev["v0"].elapsed_time(ev["v1"])
        rec["draft_ms"] = ev["s0"].elapsed_time(ev["v0"])
        rec.update({k: v.numpy().copy() for k, v in tensors.items()})
        _write(rec)


def _event():
    e = torch.cuda.Event(enable_timing=True)
    e.record()
    return e


def _patch_runner(module):
    original = module.ModelRunner.forward

    def forward(self, forward_batch, *args, **kwargs):
        track = (_cur is not None and not self.is_draft_worker and not torch.cuda.is_current_stream_capturing()
                 and (forward_batch.forward_mode.is_target_verify() or "prefill_tokens" in _cur))
        if track:
            _cur["ev"]["v0"] = _event()
        out = original(self, forward_batch, *args, **kwargs)
        if track:
            _cur["ev"]["v1"] = _event()
            cap = getattr(out, "routed_experts_output", None)
            if cap is not None:
                _cur["t"]["experts"] = _host(cap.topk, torch.int16)  # (tokens, layers, k)
        return out

    module.ModelRunner.forward = forward


def _patch_common(module):
    build, sample = module.build_tree_kernel_efficient, module.eagle_sample

    def build_tree(bonus_tokens, parent_list, top_scores_index, *args, **kwargs):
        score = torch.div(top_scores_index, _SHIFT, rounding_mode="floor")
        out = build(bonus_tokens, parent_list, top_scores_index % _SHIFT, *args, **kwargs)
        if _cur is not None:
            _cur["t"].update(score=_host(score.double() / _SCALE, torch.float32), child=_host(out[3], torch.int16),
                             sibling=_host(out[4], torch.int16), token=_host(out[5], torch.int32))
        return out

    def eagle_sample(*args, **kwargs):
        predict, accept_lens, accept_index = sample(*args, **kwargs)
        if _cur is not None:
            _cur["t"].update(accept_len=_host(accept_lens, torch.int32), accept_index=_host(accept_index, torch.int32))
        return predict, accept_lens, accept_index

    module.build_tree_kernel_efficient, module.eagle_sample = build_tree, eagle_sample


def pack_scores(score_list, index):
    flat = torch.cat(score_list, dim=1).flatten(1)
    s = torch.gather(flat, 1, index).double().clamp(0, 1)
    return index + (s * _SCALE).round().long() * _SHIFT


def _patch_worker(module):
    organize, step = module.organize_draft_results, module.EAGLEWorkerV2.forward_batch_generation

    def organize_draft_results(score_list, *args, **kwargs):  # may run inside a CUDA graph: tensor ops only
        parents, index, tokens = organize(score_list, *args, **kwargs)
        return parents, pack_scores(score_list, index), tokens

    def forward_batch_generation(self, batch, *args, **kwargs):
        global _cur, _step
        if batch.forward_mode.is_extend() or batch.is_extend_in_batch or batch.forward_mode.is_idle():
            if batch.forward_mode.is_idle() or not os.environ.get("REV_TREE_PREFILL"):
                return step(self, batch, *args, **kwargs)
            tokens = int(batch.input_ids.shape[0]) if batch.input_ids is not None else 0
            rec = {"prefill_tokens": tokens, "prefill_requests": len(batch.reqs), "t": time.time()}
            _cur = {"ev": {"s0": _event()}, "t": {}, "prefill_tokens": tokens}
            try:
                out = step(self, batch, *args, **kwargs)
                ev = _cur["ev"]
                ev["s1"] = _event()
                if "v1" in ev:
                    _pending.append((rec, _event(), ev, {}))
            finally:
                _cur = None
            return out
        reqs = list(batch.reqs)
        for r in reqs:
            if r.rid not in _seen:
                _seen.add(r.rid)
                _write({"request": r.rid, "prompt_ids": list(r.origin_input_ids)})
        queue = [(r.rid, len(r.origin_input_ids)) for r in _sched.waiting_queue] if _sched is not None else None
        rec = {"step": _step, "t": time.time(), "rids": [r.rid for r in reqs], "queue": queue}
        _cur = {"ev": {"s0": _event()}, "t": {}}
        try:
            out = step(self, batch, *args, **kwargs)
            ev = _cur["ev"]
            ev["s1"] = _event()
            _pending.append((rec, _event(), ev, _cur["t"]))
        finally:
            _cur = None
        _step += 1
        _drain()
        return out

    module.organize_draft_results = organize_draft_results
    module.EAGLEWorkerV2.forward_batch_generation = forward_batch_generation


def _patch_scheduler(module):
    original = module.Scheduler.init_model_worker

    def init_model_worker(self, *args, **kwargs):
        global _sched
        _sched = self
        return original(self, *args, **kwargs)

    module.Scheduler.init_model_worker = init_model_worker


def install(module):
    {"model_runner": _patch_runner, "eagle_worker_common": _patch_common,
     "eagle_worker_v2": _patch_worker, "scheduler": _patch_scheduler}[module.__name__.rsplit(".", 1)[-1]](module)
