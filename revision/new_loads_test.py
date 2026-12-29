"""Test T: op-offload ON and OFF at two loads that test S did not measure. python3 revision/new_loads_test.py prepare | run <on12|off12|gpu> | report | compact <on12|off12|gpu>
(LLAMA_SERVER, GGUF as in run_map.py)

RULES (Feri, 2026-12-29 1:11 AM Toronto; start confirmed by Farhoud on 29 Dec after 9:07 AM), pushed before any run of T. No rescue.
gpt-oss-20b, same binary, flags, slots 0..n-1, greedy, 256 tokens as tests H and S. 2 and 8 requests; none, 2, 4, 8 tokens checked; code, chat, QA.
Settings: 12 of 24 expert layers on the CPU with op-offload ON; the same with OFF; all experts on the GPU (0 layers). ON and OFF differ in two
 flags, as in test S.
Prompts: the three parts of test H, grouped anew. Per workload and part, in file order: prompts 0-11 are 6 batches of 2, prompts 12-35 are
 3 batches of 8. THE PROMPTS ARE NOT NEW TO THE MODEL: tests H and S used them in other groups.
Speed = mean tok/s over code, chat and QA, the three parts pooled.
T1: PASS if with 8 requests size 4 AND size 8 with ON are each at least 10% faster than the fastest of the four OFF settings at 12 layers.
T2: PASS if with 2 requests and ON size 4 is slower than no speculation.
Two separate verdicts; both are Feri's estimates from step times known before. The rest is information."""
import csv
import json
import os
import sys

import numpy as np

import op_offload_test as S

H, M, SIZES, WORK, PARTS = S.H, S.M, S.SIZES, S.WORK, S.PARTS
REQS = (2, 8)
OUT = os.environ.get("T_OUT", f"{S.BASE}/t")
#          tag, op-offload, CPU layers, title
SETUPS = {"on12": ("_t12_on", True, 12, "12 layers ON"), "off12": ("_t12_off", False, 12, "12 layers OFF"), "gpu": ("_t0", False, 0, "0 layers")}
path = lambda s: f"{OUT}/raw.20b{SETUPS[s][0]}.jsonl"


def prepare():
    os.makedirs(OUT, exist_ok=True)
    if not os.path.lexists(f"{OUT}/raw.prompts.json"):
        os.symlink("../h/raw.prompts.json", f"{OUT}/raw.prompts.json")
    print("prompts:", sum(len(v) for w in json.load(open(f"{OUT}/raw.prompts.json")).values() for v in w.values()))


def report():
    print("TEST T: 2 and 8 requests, op-offload ON against OFF. gpt-oss-20b, llama.cpp, A40 + 8 CPU threads")
    print("The prompts are those of test H in new groups: they are NOT new to the model. ON and OFF differ in two flags (see test S).\n")
    d = {s: S.load(path(s), SETUPS[s][1]) for s in SETUPS}
    v, rng = {}, np.random.default_rng(0)
    print("requests setting       |   none  size 2  size 4  size 8  tok/s | gain over no speculation, size 2, 4, 8 [95% interval]")
    for n in REQS:
        for s, (_, _, _, title) in SETUPS.items():
            if not d[s]:
                print(f"{n:8d} {title:13s} | not finished")
                continue
            x = v[s, n] = S.speeds(d[s], n)
            boot = [S.speeds(d[s], n, rng) for _ in range(2000)]
            ci = {k: np.percentile([b[k] / b[0] - 1 for b in boot], [2.5, 97.5]) * 100 for k in SIZES[1:]}
            print(f"{n:8d} {title:13s} | " + " ".join(f"{x[k]:7.1f}" for k in SIZES) + "        | " + ", ".join(f"{100 * (x[k] / x[0] - 1):+.1f}% [{ci[k][0]:+.1f}, {ci[k][1]:+.1f}]" for k in SIZES[1:]))
    print("\none step against no speculation in the same setting:")
    for s, (_, _, _, title) in SETUPS.items():
        for n in REQS if d[s] else ():
            t = {k: np.array([x for p in PARTS for w in WORK for x in d[s][p, w, n, k]]).sum(0) for k in SIZES}
            print(f"{title:13s} {n} requests: " + "; ".join(f"size {k} ({n * k} tokens): time x{t[k][1] / t[k][2] / (t[0][1] / t[0][2]):.2f}, tokens x{t[k][0] / t[k][2] / (t[0][0] / t[0][2]):.2f}" for k in SIZES[1:]))
    print()
    if d["on12"] and d["off12"]:
        off, on = v["off12", 8], v["on12", 8]
        top = max(off.values())
        print(f"8 requests, ON against the fastest OFF setting (size {max(off, key=off.get)}, {top:.1f} tok/s): " + ", ".join(f"size {k} {100 * (on[k] / top - 1):+.1f}%" for k in SIZES[1:]))
        print(f"T1 gain at 8 requests: {'PASS' if min(on[4], on[8]) >= 1.1 * top else 'FAIL'}")
    else:
        print("T1: no verdict yet")
    print(f"T2 size 4 loses at 2 requests: {'PASS' if v['on12', 2][4] < v['on12', 2][0] else 'FAIL'}" if d["on12"] else "T2: no verdict yet")


def compact(s):
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow("setup,tag,part,size,work,n,decode_tokens,decode_s,steps,drafted,accepted".split(","))
    for r in map(json.loads, open(path(s))):
        q = [x for y in r["steps"] for x in y]
        out.writerow(["20b", SETUPS[s][0], r["part"], r["size"], r["work"], r["n"], r["decode_tokens"], round(r["decode_s"], 4), round(H.table([r])[r["part"], r["work"], r["n"], r["size"]][0][2], 2), sum(x[0] for x in q), sum(x[1] for x in q)])


if __name__ == "__main__":
    if sys.argv[1] == "run":
        tag, offload, layers, _ = SETUPS[sys.argv[2]]
        assert M.THREADS == "8"
        M.OUT, M.REQS, M.BATCHES = OUT, REQS, {2: 6, 8: 3}  # run_map takes the prompts of a load after those of the smaller loads
        M.run("20b", offload, tag, layers, REQS)
    elif sys.argv[1] == "compact":
        compact(sys.argv[2])
    else:
        {"prepare": prepare, "report": report}[sys.argv[1]]()
