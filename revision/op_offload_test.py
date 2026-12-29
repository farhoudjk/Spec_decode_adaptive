"""Test S: drafting with llama.cpp's default, op-offload ON. python3 revision/op_offload_test.py prepare | run <20b|qwen> | report | compact <20b|qwen>
(LLAMA_SERVER, GGUF as in run_map.py)

RULES (Feri, approved by Farhoud, 2026-12-28 6:59 PM Toronto), pushed before any run of S. No rescue.
Why: run F (20b, 12 CPU layers, op-offload ON; information only) showed a large gain from drafting at 16 requests. It was noticed after seeing
 the data, so it is asked for again here on other prompts.
S-20b: gpt-oss-20b, 12 of 24 expert layers on the CPU, exactly the flags of F. None, 2, 4, 8 tokens checked; 1, 4, 16 requests; code, chat, QA.
 Prompts of test H: this model has not seen them with op-offload ON. All three parts are test prompts.
Baseline: the finished H run with 12 CPU layers, op-offload OFF, same prompts.
Speed = mean tok/s over code, chat and QA, the three parts pooled. The sizes are fixed, nothing is tuned.
S1: PASS if at 16 requests size 4 AND size 8 with ON are each at least 20% faster than the fastest of the four OFF settings at 16 requests.
S2: PASS if at 1 request AND at 4 requests size 4 with ON is slower than no speculation with ON.
Two separate verdicts. Information only: size 2, size 8 at 1 and 4 requests, 95% intervals, step time and tokens per step.
S-Qwen, information only, no verdict: Qwen3-30B-A3B, 12 of 48 expert layers on the CPU, op-offload ON, prompts of test Q; compared with test Q's
 run with 12 CPU layers.

Expected from the source of this build (a730967), written before the runs: an operation on CPU-held weights is moved to the GPU if it covers at
 least 32 tokens (ggml-cuda.cu:216 and 4184-4188; for the experts the count is ne[2] = tokens in the pass, line 4175-4178; asked for in
 ggml-backend.cpp:1436-1438). Requests x size reaches 32 at 16 requests with size 2, 4, 8 and at 4 requests with size 8, and nowhere else.
 The server log does not show whether an operation was moved."""
import csv
import json
import os
import sys

import numpy as np

import qwen_test as Q  # also makes the Qwen model name known to run_map

H, M = Q.H, Q.M
BASE = "results_revision/map"
REQS, SIZES, WORK, PARTS = H.REQS, M.SIZES, M.WORK, M.PARTS
#        folder, prompts, tag, CPU layers, raw file of the OFF run
SETUPS = {"20b": (f"{BASE}/s", "../h/raw.prompts.json", "_s12_on", 12, f"{BASE}/h/raw.20b_h12.jsonl"),
          "qwen": (f"{BASE}/s_qwen", "../q/raw.prompts.json", "_s12_on", 12, f"{BASE}/q/raw.qwen_12.jsonl")}


def prepare():
    for folder, source, *_ in SETUPS.values():
        os.makedirs(folder, exist_ok=True)
        if not os.path.lexists(f"{folder}/raw.prompts.json"):
            os.symlink(source, f"{folder}/raw.prompts.json")
        ps = json.load(open(f"{folder}/raw.prompts.json"))
        print(folder, "prompts:", sum(len(v) for w in ps.values() for v in w.values()), "from", source)


def load(path, offload):
    rows = [json.loads(l) for l in open(path)] if os.path.exists(path) else []
    if len({(r["part"], r["size"]) for r in rows}) != len(PARTS) * len(SIZES):
        return None
    assert all(r["offload"] == offload for r in rows)
    return H.table(rows)


def speeds(d, n, rng=None):
    """mean tok/s over the three workloads, parts pooled, for every size; rng: batches resampled, the same ones for every size"""
    v = {k: [] for k in SIZES}
    for w in WORK:
        x = {k: np.array([b for p in PARTS for b in d[p, w, n, k]]) for k in SIZES}
        i = np.arange(len(x[0])) if rng is None else rng.integers(len(x[0]), size=len(x[0]))
        for k in SIZES:
            v[k].append(x[k][i, 0].sum() / x[k][i, 1].sum())
    return {k: float(np.mean(v[k])) for k in SIZES}


def report():
    print("TEST S: llama.cpp's default, op-offload ON, against op-offload OFF on the same prompts. A40 + 8 CPU threads")
    print("ON and OFF differ in two flags: OFF has --no-op-offload and --no-host (it needs both), ON has neither. So with OFF the CPU weights are also\n"
          "repacked for faster CPU kernels, and with ON they are not.")
    for setup, (folder, _, tag, layers, off_path) in SETUPS.items():
        print(f"\n{'gpt-oss-20b, 12 of 24' if setup == '20b' else 'Qwen3-30B-A3B, 12 of 48 (information only)'}{'' if setup == '20b' else ','} expert layers on the CPU")
        on, off = load(f"{folder}/raw.{setup}{tag}.jsonl", True), load(off_path, False)
        if not on or not off:
            print("  not finished")
            continue
        print("requests op-offload |   none  size 2  size 4  size 8  tok/s | gain over no speculation, size 2, 4, 8 [95% interval]")
        a = {n: speeds(off, n) for n in REQS}
        b = {n: speeds(on, n) for n in REQS}
        rng = np.random.default_rng(0)
        for n in REQS:
            for name, d, v in (("OFF", off, a[n]), ("ON", on, b[n])):
                boot = [speeds(d, n, rng) for _ in range(2000)]
                ci = {k: np.percentile([x[k] / x[0] - 1 for x in boot], [2.5, 97.5]) * 100 for k in SIZES[1:]}
                print(f"{n:8d} {name:10s} | " + " ".join(f"{v[k]:7.1f}" for k in SIZES) + "        | " + ", ".join(f"{100 * (v[k] / v[0] - 1):+.1f}% [{ci[k][0]:+.1f}, {ci[k][1]:+.1f}]" for k in SIZES[1:]))
        print("one step with ON against no speculation with ON (requests x size of 32 or more should be computed on the GPU):")
        for n in REQS:
            s = {k: np.array([x for p in PARTS for w in WORK for x in on[p, w, n, k]]).sum(0) for k in SIZES}
            print(f"{n:8d} requests: " + "; ".join(f"size {k} ({n * k} tokens): time x{s[k][1] / s[k][2] / (s[0][1] / s[0][2]):.2f}, tokens x{s[k][0] / s[k][2] / (s[0][0] / s[0][2]):.2f}" for k in SIZES[1:]))
        top = max(a[16].values())
        print(f"16 requests, ON against the fastest OFF setting (size {max(a[16], key=a[16].get)}, {top:.1f} tok/s): " + ", ".join(f"size {k} {100 * (b[16][k] / top - 1):+.1f}%" for k in SIZES[1:]))
        if setup == "20b":
            print(f"S1 large gain at 16 requests: {'PASS' if min(b[16][4], b[16][8]) >= 1.2 * top else 'FAIL'}")
            print(f"S2 size 4 loses at 1 and 4 requests: {'PASS' if b[1][4] < b[1][0] and b[4][4] < b[4][0] else 'FAIL'}")


def compact(setup):
    folder, _, tag, *_ = SETUPS[setup]
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow("setup,tag,part,size,work,n,decode_tokens,decode_s,steps,drafted,accepted".split(","))
    for r in map(json.loads, open(f"{folder}/raw.{setup}{tag}.jsonl")):
        steps = H.table([r])[r["part"], r["work"], r["n"], r["size"]][0][2]
        s = [x for q in r["steps"] for x in q]
        out.writerow([setup, tag, r["part"], r["size"], r["work"], r["n"], r["decode_tokens"], round(r["decode_s"], 4), round(steps, 2), sum(x[0] for x in s), sum(x[1] for x in s)])


if __name__ == "__main__":
    if sys.argv[1] == "run":
        M.OUT, _, tag, layers, _ = SETUPS[sys.argv[2]]
        assert M.THREADS == "8" and os.path.exists(f"{M.OUT}/raw.prompts.json")
        M.run(sys.argv[2], True, tag, layers, REQS)
    elif sys.argv[1] == "compact":
        compact(sys.argv[2])
    else:
        {"prepare": prepare, "report": report}[sys.argv[1]]()
