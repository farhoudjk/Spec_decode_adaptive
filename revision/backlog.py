"""Runs after the placement test. python3 revision/backlog.py run <job> | report      (jobs: D E24 F G12 G0 G24)

RULES (Feri, 2026-12-27 11:50 PM Toronto), pushed before any of this data. No rescue. Rules A, B, C, C2 in placement.py do not change and none
of these runs enters them. Same prompts, sizes, parts, slot check and 1, 4, 16 requests everywhere. Gain is defined as in test A.
D, slower CPU: 20b, 12 expert layers on the CPU, 4 CPU threads instead of 8. PASS if the gain is at least 3 points lower than with 8 threads. If
 the step time without speculation rises by less than 10%, the CPU did not really get slower and D is "no test".
E, second model: 120b with 24, then 36 of 36 expert layers on the CPU, op-offload OFF; 12 layers = the finished 120b map. PASS if the gain is <= 0%
 at 24 and at 36, and never rises by more than 3 points from one placement to the next. If host memory is not enough: skip and say so.
F, llama.cpp default: 20b, 12 layers, op-offload ON. Information only.
G, repeat: 20b again at 12, then 0, then 24 layers. Information only: how much the gain moves between two identical runs.
Exact definition: step time for D = tuning runs without speculation, whole answer; the ratio 4 / 8 threads is averaged over 1, 4, 16 requests."""
import json
import os
import sys

import numpy as np

import run_map as M
from placement import REQS, gain_of
from predict_map import step_ms

JOBS = {"D": ("20b", False, "_cpu12_t4", 12), "E24": ("120b", False, "_cpu24", 24), "F": ("20b", True, "_cpu12_on", 12),
        "G12": ("20b", False, "_cpu12_r2", 12), "G0": ("20b", False, "_r2", 0), "G24": ("20b", False, "_cpu24_r2", 24)}


def load(setup, tag):
    path = M.raw(setup, tag)
    rows = [json.loads(l) for l in open(path)] if os.path.exists(path) else []
    return [r for r in rows if r["n"] in REQS] if len({(r["part"], r["size"]) for r in rows}) == 12 else None


def report():
    g = {}
    print("BACKLOG D-G: gain of the best drafting size (chosen on tuning) over no speculation, test cells, defined as in test A")
    for name, setup, tag in (("20b  0 layers", "20b", "_fixed"), ("20b 12 layers", "20b", "_cpu12"), ("20b 24 layers", "20b", "_cpu24"), ("20b 12 layers, 4 threads (D)", "20b", "_cpu12_t4"),
                             ("20b 12 layers, op-offload ON (F)", "20b", "_cpu12_on"), ("20b  0 layers, repeat (G)", "20b", "_r2"), ("20b 12 layers, repeat (G)", "20b", "_cpu12_r2"),
                             ("20b 24 layers, repeat (G)", "20b", "_cpu24_r2"), ("120b 12 layers", "120b", ""), ("120b 24 layers (E)", "120b", "_cpu24"), ("120b 36 layers (E)", "120b", "_cpu36")):
        rows = load(setup, tag)
        if rows:
            k, g[setup + tag] = gain_of(rows)
            speed = np.mean([M.speed(rows, part=("test0", "test1"), work=w, n=n, size=0) for w in M.WORK for n in REQS])
            print(f"  {name:34s} size {k}  gain {100 * g[setup + tag]:+6.1f}%   no speculation {speed:.1f} tok/s")
        else:
            print(f"  {name:34s} not finished")
    if {"20b_cpu12", "20b_cpu12_t4"} <= set(g):
        t = lambda tag, n: step_ms([r for r in load("20b", tag) if r["part"] == "tune" and r["n"] == n and r["size"] == 0], M.GEN - 1)
        slow, d = np.mean([t("_cpu12_t4", n) / t("_cpu12", n) for n in REQS]), 100 * (g["20b_cpu12_t4"] - g["20b_cpu12"])
        print(f"D slower CPU: step time x{slow:.2f}, gain {d:+.1f} points: " + ("NO TEST" if slow < 1.1 else "PASS" if d <= -3 else "FAIL"))
    e = [g.get("120b" + t) for t in ("", "_cpu24", "_cpu36")]
    if None not in e:
        print("E second model: " + ("PASS" if e[1] <= 0 and e[2] <= 0 and all(y - x <= .03 for x, y in zip(e, e[1:])) else "FAIL"))
    else:
        print("E second model: no verdict, the rule needs 24 and 36 layers")
    for t in ("", "_cpu12", "_cpu24"):
        a, b = g.get("20b" + (t or "_fixed")), g.get(f"20b{t}_r2")
        if a is not None and b is not None:
            print(f"G repeat, 20b{t or ' 0 layers'}: gain moves by {100 * (b - a):+.1f} points")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        setup, offload, tag, layers = JOBS[sys.argv[2]]
        assert M.THREADS == ("4" if sys.argv[2] == "D" else "8"), "wrong THREADS"
        M.run(setup, offload, tag, layers, REQS)
    else:
        report()
