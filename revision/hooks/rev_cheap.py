"""Verify steps limited to M experts per layer, and timing of the full step that confirms a chain of tokens.
Request ids carry the setting: "M<M>|n<batch>|<batch id>|<i>". M limits routing in verify passes only: prefill stays exact.
"conf|..." batches: on their first verify step, times on the same real batch (random order, eager code, tuned kernels)
  - the verify pass at every M (0 = all experts)
  - a full pass confirming L tokens per request: L + 1 input tokens, the last ones of each request's own text."""
import json
import os
import random

import numpy as np
import torch

import rev_merge
import rev_tree

SIZES, LIMITS = (8, 16, 24, 32), (0, 8, 12, 16)
_M, _reqs, _done = 0, None, set()


def pick_experts(logits, M, k):
    """top M experts of this layer by router weight summed over the batch; the weight is the one the layer applies
    (softmax over each token's own top k)"""
    v, i = logits.float().topk(k, -1)
    score = torch.zeros(logits.shape[-1], device=logits.device).scatter_add_(0, i.flatten(), v.softmax(-1).flatten())
    mask = torch.full_like(score, float("-inf"))
    mask[score.topk(M).indices] = 0
    return logits + mask.to(logits.dtype)


class Confirm(rev_merge.Lab):
    def __init__(self, runner, fb, ids):
        self.r, self.fb, self.ab, self.ids = runner, fb, runner.attn_backend, ids
        self.model, self.pool = runner.model, runner.req_to_token_pool
        self.n = len(fb.req_pool_indices)
        self.N = fb.input_ids.shape[0] // self.n
        self.dev = fb.input_ids.device
        ind = torch.cumsum(self.N * (fb.seq_lens.long() + self.N), 0)
        self.mask = fb.spec_info.custom_mask[:int(ind[-1])].clone()
        self.blocks = [l.mlp.experts for l in self.model.model.layers]
        self.locs = runner.token_to_kv_pool_allocator.alloc(self.n * (max(SIZES) + 1))
        assert self.locs is not None, "no free KV for the confirm pass"

    def chain(self, L):
        from sglang.srt.layers.attention import triton_backend as tb
        import copy
        fb, dev, q = self.fb, self.dev, L + 1
        ids = torch.tensor([t for r in self.ids for t in r[-q:]], device=dev, dtype=fb.input_ids.dtype)
        lens = torch.tensor([len(r) - q for r in self.ids], device=dev, dtype=fb.seq_lens.dtype)
        pos = (lens[:, None].long() + torch.arange(q, device=dev)).flatten().to(fb.positions.dtype)
        loc, idx, bs = self.locs[:self.n * q].to(fb.out_cache_loc.dtype), fb.req_pool_indices, self.n
        kv = torch.empty(int(lens.sum()), dtype=torch.int64, device=dev)
        kv_ptr = self.ab._fill_kv_indptr_and_indices(bs, lens, idx, kv).clone()
        w_ptr, w_idx, _, w_off = tb.update_sliding_window_buffer(
            torch.zeros(bs + 1, dtype=self.ab.window_kv_indptr.dtype, device=dev), self.ab.req_to_token,
            self.ab.sliding_window_size, lens, idx, bs, dev, self.ab.token_to_kv_pool)
        md = tb.ForwardMetadata(None, None, q, None, kv_ptr, kv,
                                (torch.arange(bs + 1, device=dev) * q).to(self.ab.qo_indptr.dtype), None, None,
                                w_ptr, w_idx, None, w_off,
                                swa_out_cache_loc=self.ab.token_to_kv_pool.translate_loc_from_full_to_swa(loc)
                                if self.ab.use_sliding_window_kv_pool else None)
        b = copy.copy(fb)
        b.batch_size, b.input_ids, b.positions, b.out_cache_loc, b.req_pool_indices, b.seq_lens = bs, ids, pos, loc, idx, lens
        return ids, pos, b, md, torch.arange(len(ids), device=dev)


def experiment(runner, fb):
    global _M
    old, lab = _M, Confirm(runner, fb, [list(r.origin_input_ids) for r in _reqs])
    try:
        v, chains = lab.batch(True), {L: lab.chain(L) for L in SIZES}

        def verify(M):
            global _M
            _M = M
            try:
                return lab.run(v)
            finally:
                _M = 0

        agree, E = {}, {}
        for L, x in chains.items():  # the text is the full model's own greedy text, so the pass must reproduce it
            got = lab.run(x).argmax(-1).view(lab.n, -1)[:, :-1]
            agree[L] = float((got == x[0].view(lab.n, -1)[:, 1:]).float().mean())
            E[f"confirm{L}"] = lab.experts(x)
        for M in LIMITS:
            _M = M
            E[f"verify{M}"] = lab.experts(v)
        _M = 0
        jobs = {f"verify{M}": [lambda M=M: verify(M)] for M in LIMITS}
        jobs.update({f"confirm{L}": [lambda x=x: lab.run(x)] for L, x in chains.items()})
        return {"n": lab.n, "tree": lab.N, "agree": agree, "experts": E, "ms": rev_merge.timed(jobs, random.Random(0))}
    finally:
        _M = old
        lab.close()


def _patch_runner(module):
    rev_tree._patch_runner(module)
    traced, active = module.ModelRunner.forward, {"on": False}

    def forward(self, forward_batch, *args, **kwargs):
        global _M
        verify = not self.is_draft_worker and forward_batch.forward_mode.is_target_verify() and _reqs
        if not verify:
            old, _M = _M, 0
            try:
                return traced(self, forward_batch, *args, **kwargs)
            finally:
                _M = old
        tag = _reqs[0].rid.split("|")
        if tag[0] == "conf" and tag[2] not in _done and len(_reqs) == int(tag[1][1:]):
            _done.add(tag[2])
            with torch.no_grad():
                res = experiment(self, forward_batch)
            with open(os.environ["REV_CHEAP"], "a") as f:
                f.write(json.dumps(res) + "\n")
        return traced(self, forward_batch, *args, **kwargs)

    module.ModelRunner.forward = forward


def _patch_worker(module):
    rev_tree._patch_worker(module)
    step = module.EAGLEWorkerV2.forward_batch_generation

    def forward_batch_generation(self, batch, *args, **kwargs):
        global _M, _reqs
        reqs = list(batch.reqs or [])
        tags = {r.rid.split("|")[0] for r in reqs}
        _M = int(next(iter(tags))[1:]) if len(tags) == 1 and next(iter(tags))[:1] == "M" and next(iter(tags))[1:].isdigit() else 0
        _reqs = reqs
        try:
            return step(self, batch, *args, **kwargs)
        finally:
            _M, _reqs = 0, None

    module.EAGLEWorkerV2.forward_batch_generation = forward_batch_generation


def _patch_model(module):
    init = module.GptOssSparseMoeBlock.__init__

    def __init__(self, *args, **kwargs):
        init(self, *args, **kwargs)
        self.topk.register_forward_pre_hook(
            lambda mod, a: (a[0], pick_experts(a[1], _M, self.top_k)) + tuple(a[2:]) if _M else None)

    module.GptOssSparseMoeBlock.__init__ = __init__


def install(module):
    {"model_runner": _patch_runner, "eagle_worker_v2": _patch_worker, "gpt_oss": _patch_model}[
        module.__name__.rsplit(".", 1)[-1]](module)
