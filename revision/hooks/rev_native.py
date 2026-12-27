"""Few-expert hook for gpt-oss on its native 4-bit (MXFP4) kernel, any size. Loaded on top of REV_TREE_OUT.
Request ids "<tag>|n<batch>|<batch id>|<i>":
  F<M>  verify passes may only use M experts per layer, FIXED since the last full step (F0 = all). The exact prefill plays
        the last full step: router weight (softmax over each token's top 4) summed over the last TAIL tokens per request.
  conf  F0, and on the first verify step every pass type is timed on this real batch.
  S     scoring: the text is sent as prompt; the full model's top token and the experts at its last KEEP + 1 positions are saved.
Every verify step also records the experts each token wanted before any limit ("want")."""
import json
import os
import pickle
import random

import torch

import rev_cheap
import rev_marlin
import rev_merge
import rev_tree

TAIL, KEEP = 16, 48
LIMITS = tuple(int(x) for x in os.environ.get("REV_LIMITS", "8 12 16 20").split())
SIZES = (1, 2, 4, 8, 16, 24, 32, 47)
_reqs, _M, _mode, _rows, _key = None, 0, None, None, None
_score, _mask, _want, _done = {}, {}, [], set()
_replay = {}  # router logits of the pass being timed, recorded while the right experts were loaded


def _emit(obj):
    with open(os.environ["REV_NATIVE"], "a") as f:
        f.write(json.dumps(obj) + "\n")


def limit(layer, logits, k):
    if _mode == "prefill":
        v, i = logits[_rows].float().topk(k, -1)
        s = _score.setdefault(layer, torch.zeros(logits.shape[-1], device=logits.device))
        s.scatter_add_(0, i.flatten(), v.softmax(-1).flatten())
    elif _mode == "score":
        _want.append(logits[_rows].topk(k, -1).indices)
    elif _mode == "verify":
        _want.append(logits.topk(k, -1).indices)
        if _M:
            return logits + _mask[_M][layer].to(logits.dtype)
    elif _mode == "lab":  # no recording: only what a real limited pass needs
        logits = _replay.get(layer, logits)
        if _M:
            return logits + _mask[_M][layer].to(logits.dtype)
    elif _mode == "count":
        _replay[layer] = logits.clone()
        if _M:
            logits = logits + _mask[_M][layer].to(logits.dtype)
        _want.append(torch.bincount(logits.topk(k, -1).indices.flatten(), minlength=logits.shape[-1]))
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
    def __init__(self, *a):
        super().__init__(*a)
        size = int(os.environ.get("REV_BURN_SIZE", "2048"))  # few large ones: the GPU's queue holds about 1000 commands
        self.w = torch.ones(size, size, device=self.dev, dtype=torch.float16) / size

    def split(self, x, counts, reps=6):
        """[GPU ms, GPU ms inside the experts, 1 if the GPU was never idle, eager wall ms] per repeat, first one dropped.
        Never idle: whenever the CPU issued a layer's experts, work of the layer before was still waiting on the GPU, and the
        pass was still running when the CPU had issued all of it. (Asking whether the pass had not even STARTED by then, as for
        20b, does not work for 36 layers: such a pass alone fills the GPU's queue of about 1000 commands.)
        GPU ms: the GPU is kept busy while the CPU issues the pass, so its kernels run back to back.
        Nothing is loaded while timing: the routing recorded by loads() is replayed, so every layer uses the right experts and
        token counts whatever weights are in the streaming buffer."""
        global _mode
        ev, late, out, _mode = [], [], [], "lab"

        def mark(*_):
            late.append(len(ev) > 1 and ev[-2].query())
            ev.append(torch.cuda.Event(enable_timing=True))
            ev[-1].record()

        hooks = [h for e in self.blocks for h in (e.register_forward_pre_hook(mark), e.register_forward_hook(mark))]
        assert len(_replay) == len(counts)
        rev_marlin.no_load = True
        try:
            for _ in range(reps):
                torch.cuda.synchronize()
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record(); self.run(x); b.record(); b.synchronize()
                eager = a.elapsed_time(b)
                ev.clear(); late.clear()
                for _ in range(int(os.environ.get("REV_BURN", "400"))):
                    self.w = self.w @ self.w
                a.record(); self.run(x); b.record()
                clean = not b.query() and not any(late)
                b.synchronize()
                out.append([a.elapsed_time(b), sum(p.elapsed_time(q) for p, q in zip(ev[::2], ev[1::2])), int(clean), eager])
        finally:
            _mode = "verify"
            rev_marlin.no_load = False
            _replay.clear()
            for h in hooks:
                h.remove()
        return out[1:]

    def loads(self, x):
        global _mode
        _mode = "count"; _want.clear()
        self.run(x)
        _mode = "verify"
        got = torch.stack(_want).tolist(); _want.clear()
        return got


def experiment(runner, fb):
    global _M, _mode
    rev_cheap.SIZES = SIZES
    lab, cells = Lab(runner, fb, [list(r.origin_input_ids) for r in _reqs]), []
    try:
        _mode = "lab"
        agree = {}
        for L in (16, 32):
            x = lab.chain(L)
            got = lab.run(x).argmax(-1).view(lab.n, -1)[:, :-1]
            agree[L] = float((got == x[0].view(lab.n, -1)[:, 1:]).float().mean())
        one = lab.chain(0)
        jobs = [("verify", lab.N, M, lab.batch(True)) for M in (0,) + LIMITS] + [("one", 1, M, one) for M in (0,) + LIMITS]
        jobs += [("confirm", L + 1, 0, lab.chain(L)) for L in SIZES]
        random.Random(0).shuffle(jobs)
        for kind, q, M, x in jobs:
            _M = M
            counts = lab.loads(x)
            cells.append({"kind": kind, "q": q, "M": M, "ms": lab.split(x, counts), "loads": counts})
    finally:
        _M, _mode = 0, None
        lab.close()
    return {"timing": True, "n": lab.n, "tree": lab.N, "agree": agree, "cells": cells}


def tails(fb, count):
    lens = [int(x) for x in fb.extend_seq_lens]
    assert len(lens) == len(_reqs) and sum(lens) == len(fb.input_ids)
    ends = [sum(lens[:i + 1]) for i in range(len(lens))]
    return torch.tensor([r for e, l in zip(ends, lens) for r in range(e - min(count, l), e)], device=fb.input_ids.device), lens


def _patch_runner(module):
    rev_tree._patch_runner(module)
    traced = module.ModelRunner.forward

    def forward(self, fb, *args, **kwargs):
        global _mode, _rows, _key, _M
        tag = _reqs[0].rid.split("|") if _reqs else [""]
        if self.is_draft_worker or len(tag) != 4:
            return traced(self, fb, *args, **kwargs)
        key = "|".join(tag[:3])
        try:
            if tag[0] == "S":
                if fb.forward_mode.is_target_verify() or not fb.forward_mode.is_extend():
                    return traced(self, fb, *args, **kwargs)
                _rows, lens = tails(fb, KEEP + 1)
                assert min(lens) > KEEP, "scoring prompt was split"
                _mode, got = "score", []
                _want.clear()
                hook = self.model.model.register_forward_hook(lambda m, a, o: got.append((o[0] if isinstance(o, tuple) else o)[_rows]))
                try:
                    out = traced(self, fb, *args, **kwargs)
                finally:
                    hook.remove()
                top = self.model.logits_processor._compute_lm_head(got[0], self.model.lm_head).argmax(-1).view(len(lens), -1).tolist()
                ids = torch.stack(_want, 1).to(torch.uint8).cpu().numpy().reshape(len(lens), KEEP + 1, len(_want), -1)
                with open(os.environ["REV_NATIVE"] + ".scores", "ab") as f:
                    pickle.dump({r.rid: (t, g) for r, t, g in zip(_reqs, top, ids)}, f)
                return out
            if not fb.forward_mode.is_target_verify():
                if key != _key:
                    _key = key; _score.clear(); _mask.clear()
                _rows, _ = tails(fb, TAIL)
                _mode = "prefill"
                return traced(self, fb, *args, **kwargs)
            assert key == _key, "verify step without its prefill"
            if not _mask:
                build_masks()
                _emit({"key": key, "score": [[round(v, 4) for v in _score[l].tolist()] for l in sorted(_score)]})
            if tag[0] == "conf" and key not in _done and len(_reqs) == int(tag[1][1:]):
                _done.add(key)
                with torch.no_grad():
                    _emit(experiment(self, fb))
            _mode, _M = "verify", int(tag[0][1:]) if tag[0][0] == "F" else 0
            _want.clear()
            out = traced(self, fb, *args, **kwargs)
            rev_tree._cur["t"]["want"] = rev_tree._host(torch.stack(_want, 1), torch.uint8)  # (tokens, layers, 4)
            return out
        finally:
            _mode, _M = None, 0
            _want.clear()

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
