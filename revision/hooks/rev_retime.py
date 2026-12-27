"""Second, independent pass after the sweep: output check of every setting, then winners against the SGLang default.
Every call gets a fresh input. Every round times all settings of a cell in a new random order."""
import itertools
import json
import os
import random

import torch

import rev_bench
import rev_tune
from rev_tune import BK, BM, BN

TOLERANCE = 0.02  # relative L2 error of the layer output; bf16 spacing is 2^-8 = 0.39%, so about 5 bf16 steps
ROUNDS = 12


def run(block, hidden_states):
    import sglang.srt.layers.moe.moe_runner.triton_utils as tu
    router = getattr(block, "router", None) or block.gate
    total, dim, k = router.weight.shape[0], router.weight.shape[1], block.top_k
    device = hidden_states.device
    delay = torch.randn(4096, 4096, device=device)
    torch.manual_seed(1)

    def make(m, e, skew):
        ids = torch.tensor(rev_bench.forced_ids(m, e, k, total, skew=skew), device=device)
        x = torch.randn(m, hidden_states.shape[-1], device=device, dtype=hidden_states.dtype)
        logits = torch.full((m, total), -20.0, device=device)
        logits.scatter_(1, ids, torch.linspace(2.0, 1.0, k, device=device).expand(m, k).clone())
        return x, block.topk(x[..., :dim], logits)

    def call(q, x, topk):
        if q is None:
            assert tu.get_config() is None
            return block.experts(x, topk)
        try:
            with tu.override_config(rev_tune.cfg(*q)):
                return block.experts(x, topk)
        finally:
            tu._config = None

    plan = json.load(open(os.environ["REV_RETIME"]))
    probes = [make(*c) for c in ((24, 16, True), (33, 8, False), (64, 16, True), (256, 32, False))]
    reference = [call(None, x.clone(), t).float().clone() for x, t in probes]
    repeat = max(float((call(None, x.clone(), t).float() - r).norm() / r.norm()) for (x, t), r in zip(probes, reference))
    checks = []
    for q in dict.fromkeys([(*t, 1, 4) for t in itertools.product(BM, BN, BK)] + [tuple(q) for q in plan["used"]]):
        row = {"setting": q}
        try:
            diff = [(call(q, x.clone(), t).float() - r, r) for (x, t), r in zip(probes, reference)]
            row["error"] = max(float(d.norm() / r.norm()) for d, r in diff)
            row["worst_token"] = max(float((d.norm(dim=-1) / r.norm(dim=-1)).max()) for d, r in diff)
            row["reason"] = None if row["error"] <= TOLERANCE else "output differs"
        except Exception as err:
            row["reason"] = f"{type(err).__name__}: {str(err)[:160]}"
        checks.append(row)

    rng, rows = random.Random(2), []
    for m, e, skew, settings in plan["cells"]:
        data = make(m, e, skew)
        settings = [tuple(q) if q else None for q in settings]
        times = {q: [] for q in settings}
        for q in settings:
            call(q, data[0].clone(), data[1])
        for _ in range(ROUNDS):
            for q in rng.sample(settings, len(settings)):
                reps = []
                for rep in range(6):
                    x = data[0].clone()
                    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    torch.mm(delay, delay)
                    a.record(); call(q, x, data[1]); b.record(); b.synchronize()
                    if rep:
                        reps.append(a.elapsed_time(b))
                times[q].append(sorted(reps)[2])
        rows.append({"tokens": m, "experts": e, "skew": skew, "ms": [[q, t] for q, t in times.items()]})
    return {"gpu": torch.cuda.get_device_name(), "layer": block.layer_id, "tolerance": TOLERANCE,
            "default_repeat_error": repeat, "checks": checks, "rows": rows}
