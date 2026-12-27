"""python3 revision/merge_steps.py  ->  results_revision/merge/server_steps.json
What the simulator needs besides the merged grid, from a real tuned EAGLE3 server run (run_tree.py --no-experts):
draft time per step, draft time of a prefill, step-time noise, accepted tokens per step and request, prompt lengths."""
import collections
import glob
import json
import pickle

import numpy as np

folder = "results_revision/merge"
steps, pre, prompts = [], [], {}
for path in sorted(glob.glob(f"{folder}/live/pool*.pkl.*")):
    with open(path, "rb") as f:
        rows = []
        while True:
            try:
                rows.append(pickle.load(f))
            except (EOFError, pickle.UnpicklingError):
                break
    seen = 0
    for r in rows:
        if "request" in r:
            prompts[r["request"]] = len(r["prompt_ids"])
        elif "prefill_tokens" in r:
            pre.append(r)
        elif "accept_len" in r:
            seen += 1
            if seen > 5:
                steps.append(r)
n = np.array([len(r["rids"]) for r in steps]); ver = np.array([r["verify_ms"] for r in steps])
tot = np.array([r["step_ms"] for r in steps]); oth = tot - ver
use = [k for k in np.unique(n) if (n == k).sum() >= 8]
med = {int(k): (float(np.median(ver[n == k])), float(np.median(oth[n == k])), int((n == k).sum())) for k in use}
other = np.polyfit(use, [med[k][1] for k in use], 1, w=np.sqrt([med[k][2] for k in use]))
p = np.array([r["prefill_tokens"] for r in pre]); po = np.array([r["step_ms"] - r["verify_ms"] for r in pre])
keep = po < np.percentile(po, 98)
pre_other = np.polyfit(p[keep], po[keep], 1)
noise = np.concatenate([tot[n == k] / np.median(tot[n == k]) - 1 for k in use])
noise = np.clip(noise, *np.percentile(noise, [0.5, 99.5]))
seq = collections.defaultdict(list)
for r in steps:
    for q, a in zip(r["rids"], r["accept_len"]):
        seq[q].append(int(a))
seq = [v[:-1] for v in seq.values() if len(v) > 10]
json.dump({"other_fit": other.tolist(), "prefill_other_fit": pre_other.tolist(), "noise": [float(x) for x in noise],
           "verify_ms_by_n": med, "accept_sequences": seq, "prompt_lengths": [x for x in prompts.values() if x > 60],
           "prefill_ms": [[int(r["prefill_tokens"]), int(r["prefill_requests"]), r["verify_ms"], r["step_ms"]] for r in pre]},
          open(f"{folder}/server_steps.json", "w"))
print("requests: verify ms, draft+other ms, steps:", {k: (round(a, 1), round(b, 1), c) for k, (a, b, c) in med.items()})
print("draft+other fit", other.round(3), " prefill draft+other fit", pre_other.round(4), f"({len(pre)} prefill steps)")
print(f"accepted tokens per step {np.mean(np.concatenate(seq)):.2f}, sequences {len(seq)}, prompts {len(prompts)}")
q = np.array([r["verify_ms"] for r in pre])
for lo, hi in ((0, 96), (96, 192), (192, 384), (384, 5000)):
    s = (p >= lo) & (p < hi)
    if s.any():
        print(f"real prefill passes with {lo}-{hi} tokens: {s.sum()}, mean {p[s].mean():.0f} tokens, median {np.median(q[s]):.1f} ms")
