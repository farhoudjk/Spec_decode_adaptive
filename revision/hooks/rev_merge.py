"""One verify step alone, one prefill alone, both merged in one forward pass. Runs inside a live EAGLE3 server.
Trigger file holds "n round": on the next verify pass with exactly n requests, all cells for that n are timed on that real batch
(real KV, real drafted trees), then the server's own pass runs unchanged. All three passes use the same eager code:
embedding -> layers -> norm -> LM head on every verify token and on the last prompt token."""
import copy
import json
import os
import random

import numpy as np
import torch

PROMPT = [16, 32, 64, 128, 256, 512, 1024]
REPS, WARMUP = 5, 1


class Lab:
    def __init__(self, runner, fb):
        self.r, self.fb, self.ab = runner, fb, runner.attn_backend
        self.model, self.pool = runner.model, runner.req_to_token_pool
        self.n = len(fb.req_pool_indices)
        self.N = fb.input_ids.shape[0] // self.n
        self.dev = fb.input_ids.device
        ind = torch.cumsum(self.N * (fb.seq_lens.long() + self.N), 0)
        self.mask = fb.spec_info.custom_mask[:int(ind[-1])].clone()
        self.blocks = [l.mlp.experts for l in self.model.model.layers]
        z = np.load(os.environ["REV_MERGE_PROMPTS"])["ids"]
        self.prompts = torch.tensor(z, device=self.dev, dtype=fb.input_ids.dtype)
        size = self.prompts.shape[1]
        self.locs = runner.token_to_kv_pool_allocator.alloc(size)
        assert self.locs is not None, "no free KV for the scratch prompt"
        self.slot = self.pool.free_slots[-1]
        self.pool.req_to_token[self.slot, :size] = self.locs.to(self.pool.req_to_token.dtype)

    def close(self):
        self.r.token_to_kv_pool_allocator.free(self.locs)

    def batch(self, verify, P=0, L=0, prompt=0):
        """ids, positions, forward batch, attention metadata, rows that need logits"""
        from sglang.srt.layers.attention import triton_backend as tb
        fb, dev = self.fb, self.dev
        ids, pos, loc, idx, lens, q, masks = [], [], [], [], [], [], []
        if verify:
            ids.append(fb.input_ids); pos.append(fb.positions); loc.append(fb.out_cache_loc)
            idx.append(fb.req_pool_indices); lens.append(fb.seq_lens); q += [self.N] * self.n; masks.append(self.mask)
        if P:
            ids.append(self.prompts[prompt, L:L + P]); loc.append(self.locs[L:L + P].to(fb.out_cache_loc.dtype))
            pos.append(torch.arange(L, L + P, device=dev, dtype=fb.positions.dtype))
            idx.append(torch.tensor([self.slot], device=dev, dtype=fb.req_pool_indices.dtype))
            lens.append(torch.tensor([L], device=dev, dtype=fb.seq_lens.dtype)); q.append(P)
            masks.append(torch.ones(P, L + P, dtype=self.mask.dtype, device=dev).tril(L).flatten())
        ids, pos, loc, idx, lens = map(torch.cat, (ids, pos, loc, idx, lens))
        bs, ql = len(q), torch.tensor(q, device=dev)
        ptr = lambda x: torch.cat([torch.zeros(1, device=dev, dtype=torch.long), torch.cumsum(x.long(), 0)])
        kv = torch.empty(max(1, int(lens.sum())), dtype=torch.int64, device=dev)
        kv_ptr = self.ab._fill_kv_indptr_and_indices(bs, lens, idx, kv).clone()
        w_ptr, w_idx, _, w_off = tb.update_sliding_window_buffer(
            torch.zeros(bs + 1, dtype=self.ab.window_kv_indptr.dtype, device=dev), self.ab.req_to_token,
            self.ab.sliding_window_size, lens, idx, bs, dev, self.ab.token_to_kv_pool)
        custom = verify  # prefill alone uses SGLang's normal causal path
        md = tb.ForwardMetadata(None, None, max(q), None, kv_ptr, kv, ptr(ql).to(self.ab.qo_indptr.dtype),
                                torch.cat(masks) if custom else None,
                                ptr(ql * (lens + ql)).to(self.ab.mask_indptr.dtype) if custom else None,
                                w_ptr, w_idx, None, w_off,
                                swa_out_cache_loc=self.ab.token_to_kv_pool.translate_loc_from_full_to_swa(loc)
                                if self.ab.use_sliding_window_kv_pool else None)
        b = copy.copy(fb)
        b.batch_size, b.input_ids, b.positions, b.out_cache_loc, b.req_pool_indices, b.seq_lens = bs, ids, pos, loc, idx, lens
        nv = self.n * self.N if verify else 0
        rows = torch.cat([torch.arange(nv, device=dev), torch.tensor([nv + P - 1] if P else [], device=dev, dtype=torch.long)])
        return ids, pos, b, md, rows

    def run(self, x, keep=None):
        from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
        ids, pos, b, md, rows = x
        m = self.model.model
        self.ab.forward_metadata = md
        with forward_context(ForwardContext(attn_backend=self.ab)):
            h, res = m.embed_tokens(ids), None
            for i, layer in enumerate(m.layers):
                if keep is not None:
                    keep.append((h.clone(), None if res is None else res.clone()))
                h, res = layer(pos, h, b, res)
            h = m.norm(h) if res is None else m.norm(h, res)[0]
            return self.model.logits_processor._compute_lm_head(h[rows], self.model.lm_head)

    def run_layered(self, v, c, saved, lo, hi):
        """verify in every layer; prompt tokens only in layers lo..hi-1, entering with their saved real states"""
        from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
        m, nv = self.model.model, len(v[0])
        with forward_context(ForwardContext(attn_backend=self.ab)):
            h, res = m.embed_tokens(v[0]), None
            for i, layer in enumerate(m.layers):
                if i == lo:
                    ph, pr = saved[i]
                    h = torch.cat([h, ph]); res = None if res is None else torch.cat([res, pr])
                if i == hi:
                    h, res = h[:nv], res[:nv]
                x = c if lo <= i < hi else v
                self.ab.forward_metadata = x[3]
                h, res = layer(x[1], h, x[2], res)
            h = m.norm(h, res)[0]
            rows = c[4] if hi == len(m.layers) else v[4]
            return self.model.logits_processor._compute_lm_head(h[rows], self.model.lm_head)

    def experts(self, x):
        got = []
        hooks = [e.register_forward_pre_hook(lambda mod, a: got.append(a[1].topk_ids.clone())) for e in self.blocks]
        try:
            self.run(x)
        finally:
            for h in hooks:
                h.remove()
        assert len(got) == len(self.blocks)
        return float(np.mean([len(torch.unique(g)) for g in got]))


def timed(jobs, rng):
    """jobs {name: [callables]}: random order every round, idle GPU before each pass"""
    t = {k: [] for k in jobs}
    for rep in range(REPS + WARMUP):
        for k in rng.sample(list(jobs), len(jobs)):
            fn = jobs[k][rep % len(jobs[k])]
            torch.cuda.synchronize()
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); fn(); b.record(); b.synchronize()
            if rep >= WARMUP:
                t[k].append(a.elapsed_time(b))
    return t


def experiment(runner, fb, first):
    lab, rng, rows = Lab(runner, fb), random.Random(0), []
    try:
        v = lab.batch(True)
        base = lab.run(v)
        E_v, K = lab.experts(v), len(lab.prompts)
        close = lambda a, b: [float((a.argmax(-1) == b.argmax(-1)).float().mean()), float((a.float() - b.float()).norm() / b.float().norm())]
        cells = [(P, 0) for P in PROMPT] + ([(128, 256), (256, 256)] if first and lab.n in (4, 8, 16) else [])
        for P, L in cells:
            if L:
                for k in range(K):
                    lab.run(lab.batch(False, L, 0, k))  # fills the prefix KV; all prompts share one slot
                    break
            ks = [0] if L else list(range(K))
            p = [lab.batch(False, P, L, k) for k in ks]
            c = [lab.batch(True, P, L, k) for k in ks]
            jobs = {"verify": [lambda: lab.run(v)], "prefill": [lambda x=x: lab.run(x) for x in p],
                    "merged": [lambda x=x: lab.run(x) for x in c]}
            alone, both, prompt_checks = lab.run(p[0]), lab.run(c[0]), []
            for x, y in zip(p, c):
                one, two = lab.run(x)[-1].float(), lab.run(y)[-1].float()
                top = one.topk(2).values
                prompt_checks.append([bool(one.argmax() == two.argmax()), float(top[0] - top[1]),
                                      float((one - two).abs().max())])
            row = {"n": lab.n, "tree": lab.N, "prompt": P, "prefix": L, "check_verify": close(both[:-1], base),
                   "check_prefill": close(both[-1:], alone), "prompt_checks": prompt_checks, "E_verify": E_v,
                   "E_prefill": float(np.mean([lab.experts(x) for x in p])), "E_merged": float(np.mean([lab.experts(x) for x in c]))}
            if first and L == 0 and P in (256, 512, 1024) and lab.n in (4, 8, 16):
                saved = []
                lab.run(p[0], saved)
                for lo, hi in ((0, 12), (12, 24)):
                    jobs[f"layers{lo}-{hi}"] = [lambda lo=lo, hi=hi: lab.run_layered(v, c[0], saved, lo, hi)]
            row["ms"] = timed(jobs, rng)
            rows.append(row)
    finally:
        lab.close()
    return {"n": lab.n, "seq_lens": fb.seq_lens.tolist(), "rows": rows}


def install(module):
    original, out = module.ModelRunner.forward, os.environ["REV_MERGE_OUT"]

    def forward(self, forward_batch, *args, **kwargs):
        trigger = f"{out}.trigger"
        if (not self.is_draft_worker and forward_batch.forward_mode.is_target_verify() and os.path.exists(trigger)
                and not torch.cuda.is_current_stream_capturing()
                and len(forward_batch.req_pool_indices) == int((open(trigger).read().split() or [-1])[0])):
            n = len(forward_batch.req_pool_indices)
            k = open(trigger).read().split()[1]
            os.remove(trigger)
            with torch.no_grad():
                res = experiment(self, forward_batch, k == "0")
            with open(f"{out}.n{n}.{k}.tmp", "w") as f:
                json.dump(res, f)
            os.replace(f"{out}.n{n}.{k}.tmp", f"{out}.n{n}.{k}.json")
        return original(self, forward_batch, *args, **kwargs)

    module.ModelRunner.forward = forward
