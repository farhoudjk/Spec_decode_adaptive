"""One-layer microbenchmark inside a live server: real gpt-oss weights and MoE kernel, routing forced.
Runs once, on the first eager forward of layer REV_BENCH_LAYER after the file REV_BENCH_TRIGGER exists."""
import collections
import json
import os
import random

import torch

TOKENS = [1, 2, 4, 8, 16, 24, 32, 33, 48, 64, 128, 256, 512]
EXPERTS = [4, 8, 12, 16, 24, 32]
REPS, WARMUP = 35, 5


def forced_ids(tokens, experts, k, total, seed=0, skew=False):
    """(tokens, k) ids: k different experts per token, exactly `experts` distinct overall.
    skew=False: load spread evenly. skew=True: k-1 experts get every token, the rest share the last slot."""
    chosen = random.Random(seed).sample(range(total), experts)
    if skew:
        rest = chosen[k - 1:]
        return [chosen[:k - 1] + [rest[i % len(rest)]] for i in range(tokens)]
    return [[chosen[(i * k + j) % experts] for j in range(k)] for i in range(tokens)]


def _cells(k, total, sizes=EXPERTS):
    for m in TOKENS:
        for e in sizes:
            if k <= e <= min(total, m * k):
                yield m, e, False
            if k < e <= min(total, m + k - 1):  # at e == k both layouts are the same
                yield m, e, True


def expert_bytes(experts):
    """Bytes of one expert's weights as actually resident on the GPU (bf16 for the `triton` backend)."""
    if not hasattr(experts, "named_parameters"):
        return None
    return sum(p.numel() * p.element_size() / p.shape[0] for n, p in experts.named_parameters()
               if n.endswith(("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale")))


def _time(fn, delay, reps=REPS):
    """GPU ms per call. With `delay`, a long kernel is queued first, so fn's kernels are all enqueued before
    they start and CPU launch gaps do not count."""
    times = []
    for rep in range(reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        if delay is not None:
            torch.mm(delay, delay)
        a.record()
        fn()
        b.record()
        b.synchronize()
        if rep >= WARMUP:
            times.append(a.elapsed_time(b))
    times.sort()
    n = len(times)
    return times[n // 2], times[n // 10], times[9 * n // 10]


def read_bandwidth(device):
    """Achievable GB/s: sum over a 2 GB tensor (read only)."""
    buf = torch.ones(2 * 1024 ** 3 // 4, device=device, dtype=torch.float32)
    ms = _time(lambda: buf.sum(), None, 15)[0]
    return buf.numel() * 4 / ms / 1e6


def _run(block, hidden_states):
    router = getattr(block, "router", None) or block.gate  # gpt-oss / Qwen3-MoE
    total, layer_dim, k = router.weight.shape[0], router.weight.shape[1], block.top_k
    device = hidden_states.device
    cells = list(_cells(k, total, EXPERTS if total <= 32 else EXPERTS + [48, 64, 96, 128]))
    random.Random(1).shuffle(cells)
    block_m = [None]
    try:  # record the token block size the kernel picks for each batch size
        import sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe as fm
        align = fm.moe_align_block_size

        def spy(ids, size, *args, **kwargs):
            block_m[0] = int(size)
            return align(ids, size, *args, **kwargs)
        fm.moe_align_block_size = spy
    except ImportError:
        fm = None
    delay = torch.randn(4096, 4096, device=device) if device.type == "cuda" else None
    rows = []
    for m, e, skew in cells:
        x = torch.randn(m, hidden_states.shape[-1], device=device, dtype=hidden_states.dtype)
        listed = forced_ids(m, e, k, total, skew=skew)
        ids = torch.tensor(listed, device=device)
        logits = torch.full((m, total), -20.0, device=device)
        logits.scatter_(1, ids, torch.linspace(2.0, 1.0, k, device=device).expand(m, k).clone())
        topk = block.topk(x[..., :layer_dim], logits)
        p50, p10, p90 = _time(lambda: block.experts(x, topk), delay)
        row = {"tokens": m, "experts": e, "skew": skew, "ms_p50": p50, "ms_p10": p10, "ms_p90": p90,
               "ms_p50_nodelay": _time(lambda: block.experts(x, topk), None)[0], "block_m": block_m[0]}
        if block_m[0]:
            load = collections.Counter(i for r in listed for i in r)
            row["blocks"] = sum(-(-n // block_m[0]) for n in load.values())
        rows.append(row)
    if fm is not None:
        fm.moe_align_block_size = align
    return {"gpu": torch.cuda.get_device_name(), "layer": block.layer_id,
            "expert_bytes": expert_bytes(block.experts),
            "read_gb_per_s": read_bandwidth(device) if device.type == "cuda" else None, "rows": rows}


def install(module):
    cls = getattr(module, "GptOssSparseMoeBlock", None) or module.Qwen3MoeSparseMoeBlock
    original = cls.forward_normal
    state = {"done": False}

    def forward_normal(self, hidden_states):
        if (not state["done"] and self.layer_id == int(os.environ.get("REV_BENCH_LAYER", "12"))
                and os.path.exists(os.environ["REV_BENCH_TRIGGER"])
                and not torch.cuda.is_current_stream_capturing()):
            state["done"] = True
            with torch.no_grad():
                if os.environ.get("REV_RETIME"):
                    import rev_retime
                    result = rev_retime.run(self, hidden_states)
                elif os.environ.get("REV_TUNE"):
                    import rev_tune
                    result = rev_tune.run(self, hidden_states)
                else:
                    result = _run(self, hidden_states)
            with open(os.environ["REV_BENCH_OUT"], "w") as f:
                json.dump(result, f, indent=1)
        return original(self, hidden_states)

    cls.forward_normal = forward_normal
