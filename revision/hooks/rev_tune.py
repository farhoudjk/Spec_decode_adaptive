"""Kernel-setting sweep for one MoE layer: real weights, forced even AND skewed routing, plus real routings from traces.
Runs through rev_bench's trigger.
1 screen: BLOCK_SIZE_M x N x K (group 1, 4 warps).  2 refine: group size and warps for the leading settings.
3 confirm: per token count, every finalist and the SGLang default are timed on every cell, in alternation, 6 rounds.
  Settings are chosen on rounds 0,2,4 and reported on rounds 1,3,5 (see run_tune.py), so luck is not counted as gain.
4 real: routings taken from verified trees, timed with the same finalists. They only validate the replay clock."""
import itertools
import json
import os
import time

import numpy as np
import torch

import rev_bench

TOKENS, EXPERTS = [24, 32, 33, 48, 64, 96, 128, 256], [8, 16, 24, 32]
EXTRA_TOKENS = [8, 16, 512]  # not in the report; the replay clock needs them
BM, BN, BK = [16, 32, 64, 128], [32, 64, 128, 256], [32, 64, 128, 256]
GROUP, WARPS = [1, 8, 32], [4, 8]
ROUNDS = 6


def cfg(bm, bn, bk, g=1, w=4):
    return {"BLOCK_SIZE_M": bm, "BLOCK_SIZE_N": bn, "BLOCK_SIZE_K": bk, "GROUP_SIZE_M": g, "num_warps": w}


def key(c):
    return tuple(c[k] for k in ("BLOCK_SIZE_M", "BLOCK_SIZE_N", "BLOCK_SIZE_K", "GROUP_SIZE_M", "num_warps"))


def cells(k, total):
    for m, e in itertools.product(sorted(TOKENS + EXTRA_TOKENS), EXPERTS):
        if k <= e <= min(total, m * k):
            yield m, e, False
        if k < e <= min(total, m + k - 1):
            yield m, e, True


def run(block, hidden_states):
    import sglang.srt.layers.moe.moe_runner.triton_utils as tu
    router = getattr(block, "router", None) or block.gate
    total, dim, k = router.weight.shape[0], router.weight.shape[1], block.top_k
    device = hidden_states.device
    short, long = (torch.randn(d, d, device=device) for d in (3072, 4096))
    torch.manual_seed(0)

    def make(ids):
        m = len(ids)
        x = torch.randn(m, hidden_states.shape[-1], device=device, dtype=hidden_states.dtype)
        logits = torch.full((m, total), -20.0, device=device)
        logits.scatter_(1, ids, torch.linspace(2.0, 1.0, k, device=device).expand(m, k).clone())
        return x, block.topk(x[..., :dim], logits)

    inputs = {c: make(torch.tensor(rev_bench.forced_ids(c[0], c[1], k, total, skew=c[2]), device=device))
              for c in cells(k, total)}
    real = []
    if os.environ.get("REV_TUNE_REAL"):
        z = np.load(os.environ["REV_TUNE_REAL"])
        real = [make(torch.tensor(z[n].astype(np.int64), device=device)) for n in sorted(z.files)]

    def call(c, data):
        if c is None:
            assert tu.get_config() is None, "a forced setting leaked into the default"
            return block.experts(*data)
        try:
            with tu.override_config(cfg(*c)):
                return block.experts(*data)
        finally:  # SGLang's override_config does not restore the old setting after an error
            tu._config = None

    def timed(c, data, delay, reps, warmup=2):
        times = []
        for rep in range(reps + warmup):
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            fresh = (data[0].clone(), data[1])  # the kernel writes its output over its input
            torch.mm(delay, delay)  # hides CPU launch gaps
            a.record(); call(c, fresh); b.record(); b.synchronize()
            if rep >= warmup:
                times.append(a.elapsed_time(b))
        return float(np.median(times))

    probe = [(33, 8, False), (256, 32, False), (64, 16, True)]
    reference = {c: call(None, (inputs[c][0].clone(), inputs[c][1])).float().clone() for c in probe}
    failed, screen = {}, {}

    def sweep(settings):
        for q in settings:
            if q in screen or q in failed:
                continue
            print(f"[tune] {time.strftime('%X')} screen {len(screen)} ok, {len(failed)} rejected, next {q}", flush=True)
            try:
                worst = max(float((call(q, (inputs[c][0].clone(), inputs[c][1])).float() - r).norm() / r.norm()) for c, r in reference.items())
                if worst > 0.02:
                    failed[q] = f"output differs {worst:.3f}"
                    continue
                screen[q] = {c: timed(q, d, short, 5) for c, d in inputs.items()}
            except Exception as err:
                failed[q] = str(err)[:200]

    def mean(q, m):
        return sum(t for c, t in screen[q].items() if c[0] == m)

    def leaders(m, top):
        """best settings of this token count: on average, per (tokens, experts), and per BLOCK_SIZE_M"""
        out = sorted(screen, key=lambda q: mean(q, m))[:top]
        for e in {c[1] for c in inputs if c[0] == m}:
            out += sorted(screen, key=lambda q: sum(t for c, t in screen[q].items() if c[:2] == (m, e)))[:top - 1]
        return out + [min((q for q in screen if q[0] == b), key=lambda q: mean(q, m)) for b in BM if any(q[0] == b for q in screen)]

    sizes = sorted({c[0] for c in inputs})
    sweep([key(cfg(*t)) for t in itertools.product(BM, BN, BK)])
    if len(screen) < 16:
        raise RuntimeError(f"only {len(screen)} settings usable: {list(failed.items())[:5]}")
    votes = {}
    for m in sizes:
        for q in leaders(m, 2):
            votes[q] = votes.get(q, 0) + 1
    lead = sorted(votes, key=lambda q: -votes[q])[:12]
    sweep([(*q[:3], g, w) for q in lead for g in GROUP for w in WARPS])

    final = {m: [None] + list(dict.fromkeys(leaders(m, 3))) for m in sizes}
    confirm = []
    with open(os.environ["REV_BENCH_OUT"] + ".screen", "w") as f:
        json.dump([{"setting": q, "ms": [[*c, t] for c, t in v.items()]} for q, v in screen.items()], f)
    for m in sizes:
        print(f"[tune] {time.strftime('%X')} confirm {m} tokens, {len(final[m])} settings", flush=True)
        t = {(q, c): [] for q in final[m] for c in inputs if c[0] == m}
        for _ in range(ROUNDS):
            for q, c in t:
                t[q, c].append(timed(q, inputs[c], long, 7))
        confirm += [{"tokens": c[0], "experts": c[1], "skew": c[2], "setting": q, "ms": v} for (q, c), v in t.items()]
    checked = []
    for i, data in enumerate(real):
        near = min(sizes, key=lambda m: abs(m - len(data[0])))
        t = {q: [] for q in final[near]}
        for _ in range(3):
            for q in t:
                t[q].append(timed(q, data, long, 5))
        checked.append({"index": i, "tokens": len(data[0]), "ms": [[q, float(np.median(v))] for q, v in t.items()]})
    return {"gpu": torch.cuda.get_device_name(), "layer": block.layer_id, "report_tokens": TOKENS,
            "expert_bytes": rev_bench.expert_bytes(block.experts), "failed": {str(q): v for q, v in failed.items()},
            "order": ["BLOCK_SIZE_M", "BLOCK_SIZE_N", "BLOCK_SIZE_K", "GROUP_SIZE_M", "num_warps"],
            "screen": [{"setting": q, "ms": [[*c, t] for c, t in v.items()]} for q, v in screen.items()],
            "confirm": confirm, "real": checked}
