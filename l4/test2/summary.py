"""Summary of test 2 and its rules (RULES.md). python3 summary.py FOLDER"""
import csv
import glob
import os
import re
import sys

WAYS = ("cpu_ms", "gpu_ms", "balanced_ms", "limit_ms", "random_ms")
runs = {}
for f in sorted(glob.glob(os.path.join(sys.argv[1], "results_*_*.csv"))):
    m, rep = re.match(r"results_(\w+)_(\d+)\.csv", os.path.basename(f)).groups()
    cells = {}
    for q in csv.DictReader(open(f)):
        cells.setdefault((int(q["requests"]), int(q["size"])), []).append([float(q[w]) for w in WAYS])
    runs[m, int(rep)] = {c: [sum(x) / len(v) for x in zip(*v)] for c, v in cells.items()}
reps = sorted({r for _, r in runs})
gain = lambda t: (min(t[0], t[1]) / t[2] - 1, t[3] / t[2] - 1, t[4] / t[2] - 1)
pct = lambda v: "/".join(f"{100 * x:+.0f}" for x in v)
for m in ("20b", "qwen"):
    print(f"\n{m}: balanced split against ... (%), repetitions {'/'.join(map(str, reps))}\nrequests drafts | balanced ms | best of CPU or GPU alone | fixed limit | random choice")
    for c in runs[m, reps[0]]:
        g = [gain(runs[m, r][c]) for r in reps]
        print(f"{c[0]:8d} {max(0, c[1] - 1):6d} | {runs[m, reps[0]][c][2]:11.2f} | {pct(x[0] for x in g):>24s} | {pct(x[1] for x in g):>11s} | {pct(x[2] for x in g):>13s}")
main = (16, 4)
ok = lambda b: "PASS" if b else "FAIL"
a = [gain(runs["qwen", r][main])[0] for r in reps]
b = {m: [gain(runs[m, r][main])[1] for r in reps] for m in ("20b", "qwen")}
wins = [sum(runs[m, r][c][2] <= min(runs[m, r][c][i] for i in (0, 1, 3, 4)) for m in ("20b", "qwen") for c in runs[m, r]) for r in reps]
total = sum(len(runs[m, reps[0]]) for m in ("20b", "qwen"))
print("\nRULES, fixed before the run (16 requests, 3 drafts; every repetition must hold)")
print(f"A  Qwen: balanced at least 25% faster than the better of CPU alone and GPU alone: {pct(a)} -> {ok(min(a) >= .25)}")
print(f"B  both models: balanced at least 15% faster than the fixed limit: 20b {pct(b['20b'])}, Qwen {pct(b['qwen'])} -> {ok(min(b['20b'] + b['qwen']) >= .15)}")
print(f"C  balanced is the fastest of the five ways in at least 40 of {total} settings: {'/'.join(map(str, wins))} -> {ok(min(wins) >= 40)}")
if len(reps) < 3:
    print("TRIAL ONLY: fewer than 3 repetitions, so no result counts.")
