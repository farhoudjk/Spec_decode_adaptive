"""python3 revision/run_tune.py [--retime | --report]  ->  results_revision/kernel_tune.json, kernel_tune.txt
MoE kernel settings per (tokens, experts), even and skewed routing. Three choices are compared:
  default   SGLang's built-in setting
  tokens    best single setting per token count (what an SGLang tuning file can express)
  joint     best setting per (tokens, experts)
Neither choice sees the skew. Gains come only from a second, independent pass that re-times winners against the default."""
import collections
import glob
import json
import os
import random
import sys

import numpy as np

import server

out = os.path.abspath("results_revision")
result, trigger, real = f"{out}/kernel_tune.json", f"{out}/tune.trigger", f"{out}/kernel_tune_real.npz"
plan, retimed = f"{out}/kernel_retime_plan.json", f"{out}/kernel_retime.json"


def sample_real(trees, count=40):
    """Routings of real sub-trees: random step, layer and tree budget. Saved so the replay clock can be checked."""
    from replay import read, parents
    rng, arrays = random.Random(0), {}
    steps = [r for p in sorted(glob.glob(f"{trees}/pool*.pkl.*")) for r in read(p)[1][5::7]]
    while len(arrays) < count:
        r = rng.choice(steps)
        n, N = r["child"].shape
        k, layer = rng.choice([4, 6, 8, 12, 16, 32]), rng.randrange(r["experts"].shape[1])
        if not 8 <= n * k <= 512:
            continue
        score = np.concatenate([np.full((n, 1), 9.0), r["score"]], 1)
        keep = np.argsort(-score, 1, kind="stable")[:, :k]
        ids = r["experts"].reshape(n, N, *r["experts"].shape[1:])[np.arange(n)[:, None], keep][:, :, layer].reshape(n * k, -1)
        if (ids >= 0).all():
            arrays[f"r{len(arrays):03d}"] = ids.astype(np.int16)
    np.savez_compressed(real, **arrays)


def launch(path, log, env):
    for p in (path, trigger):
        if os.path.exists(p):
            os.remove(p)
    port = 30944
    proc = server.launch(port, f"{out}/{log}", {"REV_BENCH_OUT": path, "REV_BENCH_TRIGGER": trigger, **env},
                         ["--cuda-graph-backend-decode", "disabled", "--cuda-graph-backend-prefill", "disabled",
                          "--watchdog-timeout", "7200", "--skip-server-warmup"])  # its own warmup request dies after 600 s
    try:
        server.wait_for_server(port, proc, timeout_s=1800)
        open(trigger, "w").close()
        server.send_one(port, "Write a short function that adds two numbers.", 8, request_timeout_s=5400)
    finally:
        server.stop_server(proc, port)
        os.path.exists(trigger) and os.remove(trigger)


def collect():
    sample_real(f"{out}/tree_gptoss")
    launch(result, "server_tune.log", {"REV_TUNE": "1", "REV_TUNE_REAL": real})


def choose(d):
    """{"tokens": {m: setting}, "joint": {(m, e): setting}} from rounds 0, 2, 4, and the times of the other rounds."""
    pick, rep = collections.defaultdict(dict), collections.defaultdict(dict)
    for r in d["confirm"]:
        q, c = tuple(r["setting"]) if r["setting"] else None, (r["tokens"], r["experts"], r["skew"])
        pick[c][q], rep[c][q] = float(np.median(r["ms"][0::2])), float(np.median(r["ms"][1::2]))
    best = lambda group: min(pick[group[0]], key=lambda q: sum(pick[c][q] for c in group))
    ms, me = sorted({c[0] for c in pick}), sorted({c[:2] for c in pick})
    return {"tokens": {m: best([c for c in pick if c[0] == m]) for m in ms},
            "joint": {x: best([c for c in pick if c[:2] == x]) for x in me}}, rep


def retime():
    """independent second pass: output check, then winners against the default"""
    d = json.load(open(result))
    sel, rep = choose(d)
    cells = [[*c, list(dict.fromkeys([None, sel["tokens"][c[0]], sel["joint"][c[:2]]]))]
             for c in sorted(rep) if c[0] in d["report_tokens"]]
    used = sorted({q for *_, qs in cells for q in qs if q})
    json.dump({"cells": cells, "used": used}, open(plan, "w"))
    launch(retimed, "server_retime.log", {"REV_RETIME": plan})


def report():
    d, r2 = json.load(open(result)), json.load(open(retimed))
    sel, _ = choose(d)
    print(r2["gpu"], "layer", r2["layer"], "| setting = BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K, GROUP_SIZE_M, num_warps")

    print("\n1. SGLang default against the G1 microbenchmark (flag: more than 5% apart)")
    g1 = {(r["tokens"], r["experts"], r["skew"]): r["ms_p50"] for r in json.load(open(f"{out}/microbench.json"))["rows"]}
    new = {"sweep": {(r["tokens"], r["experts"], r["skew"]): float(np.median(r["ms"])) for r in d["confirm"] if r["setting"] is None},
           "re-time": {(r["tokens"], r["experts"], r["skew"]): float(np.median(dict((str(q), t) for q, t in r["ms"])["None"])) for r in r2["rows"]}}
    for name, t in new.items():
        gap = {c: 100 * (t[c] / g1[c] - 1) for c in sorted(t) if c in g1}
        bad = {c: v for c, v in gap.items() if abs(v) > 5}
        print(f"   {name}: {len(gap)} shared cells, median {np.median(list(gap.values())):+.1f}%, range {min(gap.values()):+.1f}% to "
              f"{max(gap.values()):+.1f}%, flagged {len(bad)}" + "".join(f"\n      FLAG {c[0]} tokens, {c[1]} experts, "
              f"{'skewed' if c[2] else 'even'}: {v:+.1f}%" for c, v in bad.items()))

    tol = r2["tolerance"]
    grid = [c for c in r2["checks"] if tuple(c["setting"][3:]) == (1, 4)][:64]
    ok = [c for c in grid if not c["reason"]]
    print(f"\n2. Output check: relative L2 error of the layer output <= {100 * tol:.0f}% (bf16 spacing 2^-8 = 0.39%, so about 5 steps)")
    print(f"   default repeated against itself {100 * r2['default_repeat_error']:.2f}%; accepted settings: largest error "
          f"{100 * max(c['error'] for c in ok):.2f}%, largest single-token error {100 * max(c['worst_token'] for c in ok):.2f}%")
    print(f"\n3. Usable: {len(ok)} of {len(grid)} grid settings (group 1, 4 warps); the sweep itself timed "
          f"{len(d['screen'])} settings including group/warp variants, {len(d['failed'])} rejected")
    why = collections.defaultdict(list)
    for c in grid:
        if c["reason"]:
            why[c["reason"].split(", Required")[0]].append(tuple(c["setting"][:3]))
    for reason, qs in why.items():
        print(f"   {len(qs)} x {reason}: {qs}")

    print("\n4. Re-timed ms: new server, winners and default only, fresh inputs, random order in each of 12 rounds")
    print("   gain = median over rounds of the paired speed ratio [10th, 90th percentile of rounds]")
    print(" tok exp routing  default  tokens   joint |      tokens/default           joint/default            joint/tokens      | joint setting")
    tot = collections.defaultdict(list)
    for r in r2["rows"]:
        t = {tuple(q) if q else None: np.array(v) for q, v in r["ms"]}
        m, e = r["tokens"], r["experts"]
        x = [t[None], t[sel["tokens"][m]], t[sel["joint"][m, e]]]
        tot[m].append(x)

        def gain(a, b):
            z = 100 * (x[a] / x[b] - 1)
            return f"{np.median(z):+6.1f}% [{np.percentile(z, 10):+5.1f},{np.percentile(z, 90):+5.1f}]"
        print(f"{m:4d} {e:3d} {'skewed' if r['skew'] else 'even':7s} " + " ".join(f"{np.median(v):7.3f}" for v in x)
              + f" | {gain(0, 1):>22s} {gain(0, 2):>23s} {gain(1, 2):>23s} | {sel['joint'][m, e]}")
    print("\n   summed over a token count's cells")
    for m, v in list(tot.items()) + [("all", [x for v in tot.values() for x in v])]:
        t = np.median(np.sum(v, 0), 1)
        print(f"   {m!s:>4s}  tokens/default {100 * (t[0] / t[1] - 1):+5.1f}%  joint/default {100 * (t[0] / t[2] - 1):+5.1f}%  "
              f"joint/tokens {100 * (t[1] / t[2] - 1):+5.1f}%   tokens-only setting {sel['tokens'].get(m, '')}")


if __name__ == "__main__":
    if not {"--report", "--retime"} & set(sys.argv):
        collect()
    if "--report" not in sys.argv:
        retime()
    report()
