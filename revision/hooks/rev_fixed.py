"""Verify steps limited to M experts per layer that stay FIXED between full steps (offloading: the experts on the GPU).
Request ids: "F<M>|n<batch>|<batch id>|<i>" (F0 = all experts) and "conf|n<batch>|<batch id>|<i>" for the timing passes.
The exact prefill plays the last full step: router weight (softmax over each token's top 4) summed over the last TAIL
tokens of every request in the batch ranks the experts of each layer; verify passes may only use the first M.
Also recorded per step: the experts each token wanted before the limit (prefetch hints)."""
import json
import os
import random

import torch

import rev_cheap
import rev_merge
import rev_tree

TAIL, LIMITS, SIZES = 16, (8, 12, 16, 20), (1, 2, 4, 8, 16, 24, 32, 47)
_reqs, _M, _mode, _rows, _key = None, 0, None, None, None
_score, _mask, _want, _done = {}, {}, [], set()


def _emit(obj):
    with open(os.environ["REV_FIXED"], "a") as f:
        f.write(json.dumps(obj) + "\n")


def limit(layer, logits, k):
    """called with the router logits of every MoE layer"""
    if _mode == "prefill":
        v, i = logits[_rows].float().topk(k, -1)
        s = _score.setdefault(layer, torch.zeros(logits.shape[-1], device=logits.device))
        s.scatter_add_(0, i.flatten(), v.softmax(-1).flatten())
    elif _mode == "verify" and _M:
        _want.append(logits.topk(k, -1).indices)
        return logits + _mask[_M][layer].to(logits.dtype)
    return logits


def build_masks():
    _mask.clear()
    for M in LIMITS:
        _mask[M] = {}
        for layer, s in _score.items():
            m = torch.full_like(s, float("-inf"))
            m[s.topk(M).indices] = 0
            _mask[M][layer] = m


class Lab(rev_cheap.Confirm):
    def split(self, x, reps=6):
        """[total ms, summed ms inside the experts, 1 if free of CPU waits, eager total ms] of one pass, first repeat dropped.
        The GPU is kept busy while the CPU issues the pass, so its kernels run back to back, as in a CUDA graph.
        Without this, small passes only show how fast the CPU can issue work."""
        w = torch.ones(2048, 2048, device=self.dev, dtype=torch.float16) / 2048
        ev = []
        mark = lambda *_: (ev.append(torch.cuda.Event(enable_timing=True)), ev[-1].record())[0] and None
        hooks = [h for e in self.blocks for h in (e.register_forward_pre_hook(mark), e.register_forward_hook(mark))]
        out = []
        try:
            for _ in range(reps):
                ev.clear(); torch.cuda.synchronize()
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record(); self.run(x); b.record(); b.synchronize()
                eager = a.elapsed_time(b)
                ev.clear()
                for _ in range(300):
                    w = w @ w
                a.record(); self.run(x); b.record()
                clean = not a.query()  # the GPU had not even started the pass when the CPU finished issuing it
                b.synchronize()
                out.append([a.elapsed_time(b), sum(p.elapsed_time(q) for p, q in zip(ev[::2], ev[1::2])), int(clean), eager])
        finally:
            for h in hooks:
                h.remove()
        return out[1:]

    def ids_used(self, x):
        got = []
        hooks = [e.register_forward_pre_hook(lambda mod, a: got.append(a[1].topk_ids.clone())) for e in self.blocks]
        try:
            self.run(x)
        finally:
            for h in hooks:
                h.remove()
        return torch.stack([torch.bincount(g.flatten().long(), minlength=32) for g in got]).tolist()


def experiment(runner, fb):
    global _M
    rev_cheap.SIZES = SIZES  # scratch KV size
    lab, cells = Lab(runner, fb, [list(r.origin_input_ids) for r in _reqs]), []
    try:
        jobs = [("verify", lab.N, M, lab.batch(True)) for M in (0,) + LIMITS]
        jobs += [("confirm", L + 1, 0, lab.chain(L)) for L in SIZES]
        one = lab.chain(0)
        jobs += [("one", 1, M, one) for M in (0,) + LIMITS]
        random.Random(0).shuffle(jobs)
        for kind, q, M, x in jobs:
            _M = M
            cells.append({"kind": kind, "q": q, "M": M, "ms": lab.split(x), "loads": lab.ids_used(x)})
            _want.clear()
    finally:
        _M = 0
        lab.close()
    return {"timing": True, "n": lab.n, "tree": lab.N, "cells": cells}


def _patch_runner(module):
    rev_tree._patch_runner(module)
    traced = module.ModelRunner.forward

    def forward(self, fb, *args, **kwargs):
        global _mode, _rows, _key, _M
        tag = _reqs[0].rid.split("|") if _reqs else [""]
        if self.is_draft_worker or len(tag) != 4:
            return traced(self, fb, *args, **kwargs)
        M = int(tag[0][1:]) if tag[0][0] == "F" else 0
        key = "|".join(tag[:3])
        try:
            if not fb.forward_mode.is_target_verify():
                if key != _key:
                    _key = key; _score.clear(); _mask.clear()
                lens = [int(x) for x in fb.extend_seq_lens]
                assert len(lens) == len(_reqs) and sum(lens) == len(fb.input_ids)
                ends = [sum(lens[:i + 1]) for i in range(len(lens))]
                _rows = torch.tensor([r for e, l in zip(ends, lens) for r in range(e - min(TAIL, l), e)], device=fb.input_ids.device)
                _mode = "prefill"
                return traced(self, fb, *args, **kwargs)
            assert key == _key, "verify step without its prefill"
            if not _mask:
                build_masks()
                _emit({"key": key, "score": [[round(v, 4) for v in _score[l].tolist()] for l in sorted(_score)]})
            _mode, _M = "verify", 0
            if tag[0] == "conf" and key not in _done and len(_reqs) == int(tag[1][1:]):
                _done.add(key)
                with torch.no_grad():
                    _emit(experiment(self, fb))
            _M = M
            _want.clear()
            out = traced(self, fb, *args, **kwargs)
            if _want:
                rev_tree._cur["t"]["want"] = rev_tree._host(torch.stack(_want, 1), torch.int8)  # (tokens, layers, 4)
            return out
        finally:
            _mode, _M = None, 0

    module.ModelRunner.forward = forward


def _patch_worker(module):
    rev_tree._patch_worker(module)
    step = module.EAGLEWorkerV2.forward_batch_generation

    def forward_batch_generation(self, batch, *args, **kwargs):
        global _reqs
        _reqs = list(batch.reqs or [])
        try:
            return step(self, batch, *args, **kwargs)
        finally:
            _reqs = None

    module.EAGLEWorkerV2.forward_batch_generation = forward_batch_generation


def _patch_model(module):
    init = module.GptOssSparseMoeBlock.__init__

    def __init__(self, *args, **kwargs):
        init(self, *args, **kwargs)
        self.topk.register_forward_pre_hook(
            lambda mod, a: (a[0], limit(self.layer_id, a[1], self.top_k)) + tuple(a[2:]) if _mode else None)

    module.GptOssSparseMoeBlock.__init__ = __init__


def install(module):
    {"model_runner": _patch_runner, "eagle_worker_v2": _patch_worker, "gpt_oss": _patch_model}[
        module.__name__.rsplit(".", 1)[-1]](module)
