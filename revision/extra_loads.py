"""Jobs U, V, W: more speeds with op-offload ON and OFF. INFORMATION ONLY, no pass marks, no verdicts.
python3 revision/extra_loads.py prepare | run <name> | report | compact <name>      (names: see RUNS; LLAMA_SERVER, GGUF as in run_map.py)

Asked for by Feri (2026-12-29 1:11 AM Toronto), put in the queue by Farhoud on 29 Dec after T had started. Written before any of these runs.
Same binary, flags, slots 0..n-1, greedy, 256 tokens as tests H and S. None, 2, 4, 8 tokens checked; code, chat, QA. ON and OFF differ in two
 flags, as in test S. The prompts are those of tests H and Q: they are NOT new to the models.
U: more batches with 16 requests. gpt-oss-20b, 12 CPU layers ON, 12 OFF, 0 layers. Per workload the 84 prompts that test H sent (28 of every
 part, in file order), regrouped as 5 batches of 16; the last 4 stay out.
V: copying at other shares. gpt-oss-20b, ON with 6, 24, 3 CPU layers; 1, 4, 16 requests, parts and batches as in test S. OFF for 3 and 6 layers
 on the same prompts is test H. For 24 layers OFF was only measured on other prompts, so it is not compared here.
W: Qwen3-30B-A3B, 24 of 48 layers on the CPU, OFF and ON, 8 requests, parts test0 and test1, 3 batches of 8 per workload and part (prompts 0-23)."""
import csv
import json
import os
import sys

import numpy as np

import op_offload_test as S

H, M, SIZES, WORK, B = S.H, S.M, S.SIZES, S.WORK, S.BASE
P3, HB = M.PARTS, dict(M.BATCHES)
U, V, W = (("all",), {16: 5}, (16,)), (P3, HB, H.REQS), (("test0", "test1"), {8: 3}, (8,))
#        folder, model, tag, op-offload, CPU layers, (parts, batches, requests)
RUNS = {"u_on12": ("u", "20b", "_u12_on", True, 12, U), "u_off12": ("u", "20b", "_u12_off", False, 12, U), "u_gpu": ("u", "20b", "_u0", False, 0, U),
        "v_on6": ("v", "20b", "_v6_on", True, 6, V), "v_on24": ("v", "20b", "_v24_on", True, 24, V), "v_on3": ("v", "20b", "_v3_on", True, 3, V),
        "w_off24": ("w", "qwen", "_w24_off", False, 24, W), "w_on24": ("w", "qwen", "_w24_on", True, 24, W)}
path = lambda r: f"{B}/{RUNS[r][0]}/raw.{RUNS[r][1]}{RUNS[r][2]}.jsonl"


def prepare():
    for d, src in (("v", "../h/raw.prompts.json"), ("w", "../q/raw.prompts.json")):
        os.makedirs(f"{B}/{d}", exist_ok=True)
        if not os.path.lexists(f"{B}/{d}/raw.prompts.json"):
            os.symlink(src, f"{B}/{d}/raw.prompts.json")
    os.makedirs(f"{B}/u", exist_ok=True)
    ps, out = json.load(open(f"{B}/h/raw.prompts.json")), {}
    for w in WORK:
        x = []
        for p in P3:
            for n in H.REQS:
                i = sum(m * HB[m] for m in M.REQS if m < n)
                x += ps[w][p][i:i + n * HB[n]]
        assert len(x) == 84 == len({tuple(t) for t in x})
        out[w] = {"tune": ps[w]["tune"][:1], "all": x[:80]}  # "tune" is only the warm-up prompt
    json.dump(out, open(f"{B}/u/raw.prompts.json", "w"))
    print("prompts ready:", {w: len(out[w]["all"]) for w in WORK})


def load(r):
    _, _, _, off, _, (parts, _, _) = RUNS[r]
    S.PARTS = parts
    return S.load(path(r), off)


def lines(title, d, reqs):
    rng = np.random.default_rng(0)
    for n in reqs:
        if d is None:
            print(f"{title:24s} {n:3d} requests | not run or not finished")
            continue
        x, boot = S.speeds(d, n), [S.speeds(d, n, rng) for _ in range(2000)]
        g = []
        for k in SIZES[1:]:
            lo, hi = np.percentile([b[k] / b[0] - 1 for b in boot], [2.5, 97.5]) * 100
            g.append(f"{100 * (x[k] / x[0] - 1):+.1f}% [{lo:+.1f}, {hi:+.1f}]")
        t = {k: np.array([y for p in S.PARTS for w in WORK for y in d[p, w, n, k]]).sum(0) for k in SIZES}
        step = ", ".join(f"x{t[k][1] / t[k][2] / (t[0][1] / t[0][2]):.2f}/x{t[k][0] / t[k][2] / (t[0][0] / t[0][2]):.2f}" for k in SIZES[1:])
        print(f"{title:24s} {n:3d} requests | " + " ".join(f"{x[k]:6.1f}" for k in SIZES) + " | " + ", ".join(g) + " | " + step)


def report():
    print("JOBS U, V, W: INFORMATION ONLY, no verdicts. llama.cpp, A40 + 8 CPU threads. The prompts are not new to the models (tests H, Q).")
    print("Columns: tok/s with none, 2, 4, 8 tokens checked | gain of 2, 4, 8 over none [95% interval] | one step of 2, 4, 8 against none: time/tokens")
    print("\nU  gpt-oss-20b, 5 batches of 16 per workload")
    for r, t in (("u_on12", "12 layers ON"), ("u_off12", "12 layers OFF"), ("u_gpu", "0 layers")):
        lines(t, load(r), (16,))
    print("\nV  gpt-oss-20b, ON at other shares; OFF on the same prompts is test H")
    for n in (3, 6, 24):
        lines(f"{n} layers ON", load(f"v_on{n}"), H.REQS)
        if n != 24:
            lines(f"{n} layers OFF (test H)", S.load(f"{B}/h/raw.20b_h{n}.jsonl", False), H.REQS)
    print("\nW  Qwen3-30B-A3B, 24 of 48 layers on the CPU")
    for r, t in (("w_on24", "24 layers ON"), ("w_off24", "24 layers OFF")):
        lines(t, load(r), (8,))


def compact(r):
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow("setup,tag,part,size,work,n,decode_tokens,decode_s,steps,drafted,accepted".split(","))
    for x in map(json.loads, open(path(r))):
        q = [y for z in x["steps"] for y in z]
        steps = H.table([x])[x["part"], x["work"], x["n"], x["size"]][0][2]
        out.writerow([RUNS[r][1], RUNS[r][2], x["part"], x["size"], x["work"], x["n"], x["decode_tokens"], round(x["decode_s"], 4), round(steps, 2), sum(y[0] for y in q), sum(y[1] for y in q)])


if __name__ == "__main__":
    if sys.argv[1] == "run":
        d, model, tag, off, layers, (parts, batches, reqs) = RUNS[sys.argv[2]]
        assert M.THREADS == "8"
        M.OUT, M.PARTS, M.BATCHES = f"{B}/{d}", parts, batches
        if batches is not HB:
            M.REQS = reqs
        M.run(model, off, tag, layers, reqs)
    elif sys.argv[1] == "compact":
        compact(sys.argv[2])
    else:
        {"prepare": prepare, "report": report}[sys.argv[1]]()
