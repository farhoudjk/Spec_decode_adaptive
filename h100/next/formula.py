"""Step time from tokens and experts. N = users x step size (no drafts: 1 token per user), E(N) = different experts per layer that N tokens use.
everything in GPU memory: G = g0 + g1 E + g2 N + g3 (number of drafts)        one layer on the CPU: C = c0 + c1 E + c2 N        one layer copied to the GPU: s E (from 32 tokens on)
python3 formula.py predict RAW_TEST3 OUT.json      fits on test 3 only (gpt-oss-20b, 12 layers in RAM) and stores the predictions
python3 formula.py judge OUT.json RESULTS_FOLDER   compares them with 20b_curve, 20b_big and 20b_drafts"""
import glob
import gzip
import json
import sys
from itertools import combinations
from math import log

# E(N): recorded on gpt-oss-20b for the paper (1 to 128 tokens; means of the loads with the same number of tokens), linear in log N between them
COUNT = {1: 4.0, 2: 6.2, 4: 10.3, 8: 14.0, 16: 20.0, 32: 23.0, 64: 26.5, 128: 28.2}
CELLS, LAYERS = [(n, z) for n in (1, 4, 16) for z in (0, 2, 4, 8)], 12
tokens = lambda c: c[0] * max(c[1], 1)
drafts = lambda c: max(c[1] - 1, 0)


def E(N):
    lo = max(n for n in COUNT if n <= N)
    hi = min((n for n in COUNT if n >= N), default=lo)
    return COUNT[lo] if lo == hi else COUNT[lo] + (COUNT[hi] - COUNT[lo]) * log(N / lo) / log(hi / lo)


def solve(A, b):
    n = len(b)
    M = [r[:] + [x] for r, x in zip(A, b)]
    for i in range(n):
        p = max(range(i, n), key=lambda r: abs(M[r][i]))
        M[i], M[p] = M[p], M[i]
        for r in range(n):
            if r != i:
                f = M[r][i] / M[i][i]
                M[r] = [x - f * y for x, y in zip(M[r], M[i])]
    return [M[i][n] / M[i][i] for i in range(n)]


def fit(X, y, full):
    """least squares of (X p - y) / full with p >= 0"""
    best = None
    for r in range(1, len(X[0]) + 1):
        for s in combinations(range(len(X[0])), r):
            A = [[sum(x[i] * x[j] / f ** 2 for x, f in zip(X, full)) for j in s] for i in s]
            try:
                p = solve(A, [sum(x[i] * v / f ** 2 for x, v, f in zip(X, y, full)) for i in s])
            except ZeroDivisionError:
                continue
            if min(p) >= 0:
                e = sum(((sum(x[i] * q for i, q in zip(s, p)) - v) / f) ** 2 for x, v, f in zip(X, y, full))
                if best is None or e < best[0]:
                    best = e, [dict(zip(s, p)).get(i, 0.) for i in range(len(X[0]))]
    return best[1]


def steps(files):
    """ms per step; the faster of the two runs of a load counts"""
    b = {}
    for f in files:
        for line in gzip.open(f, "rt"):
            r = json.loads(line)
            k = r["part"], r["way"], r["size"], r["work"], r["n"], r["j"]
            if k not in b or r["decode_tokens"] / r["decode_s"] > b[k]["decode_tokens"] / b[k]["decode_s"]:
                b[k] = {x: r[x] for x in ("decode_tokens", "decode_s", "accepted", "drafted")}
    out = {}
    for way, n, z in {(k[1], k[4], k[2]) for k in b}:
        x = [v for k, v in b.items() if (k[1], k[4], k[2]) == (way, n, z)]
        per = 1 + (z - 1) * sum(v["accepted"] for v in x) / sum(v["drafted"] for v in x) if z else 1.
        out[way, n, z] = 1000 * n * per * sum(v["decode_s"] for v in x) / sum(v["decode_tokens"] for v in x)
    return out


if sys.argv[1] == "predict":
    t = steps([sys.argv[2]])
    row = lambda c: [1., E(tokens(c)), float(tokens(c))]
    g = fit([row(c) + [float(drafts(c))] for c in CELLS], [t["gpu", *c] for c in CELLS], [t["gpu", *c] for c in CELLS])
    G = lambda c: sum(a * b for a, b in zip(g, row(c) + [drafts(c)]))
    c_ = fit([[LAYERS * x for x in row(c)] for c in CELLS], [t["cpu", *c] - G(c) for c in CELLS], [t["cpu", *c] for c in CELLS])
    big = [c for c in CELLS if tokens(c) >= 32]
    s = fit([[LAYERS * E(tokens(c))] for c in big], [t["copy", *c] - G(c) for c in big], [t["copy", *c] for c in big])
    f = {"gpu": G, "cpu": lambda c: G(c) + LAYERS * sum(a * b for a, b in zip(c_, row(c))), "copy": lambda c: G(c) + LAYERS * s[0] * E(tokens(c))}
    new = [(n, 0) for n in (2, 8, 64, 128)] + [(n, z) for n in (1, 4, 16) for z in (3, 6)]
    pred = {f"{w}|{n}|{z}": round(f[w]((n, z)), 2) for w in f for n, z in new if w != "copy" or tokens((n, z)) >= 32}
    json.dump({"numbers": {"GPU part: fixed, per expert, per token, per draft": g, "CPU layer: fixed, per expert, per token": c_, "copy, per expert": s}, "step_time_ms": pred}, open(sys.argv[3], "w"), indent=1)
    print({k: [round(x, 4) for x in v] for k, v in (("GPU", g), ("CPU layer", c_), ("copy", s))}, pred, sep="\n")
else:
    p = json.load(open(sys.argv[2]))["step_time_ms"]
    t = steps([x for s in ("20b_curve", "20b_big", "20b_drafts") for x in glob.glob(f"{sys.argv[3]}/{s}/raw.full.jsonl.gz")])
    for way in ("cpu", "copy", "gpu"):
        x = [(k, v, t[way, int(k.split("|")[1]), int(k.split("|")[2])]) for k, v in p.items() if k.startswith(way + "|") and (way, int(k.split("|")[1]), int(k.split("|")[2])) in t]
        if not x:
            continue
        e = [abs(v / m - 1) for _, v, m in x]
        print(way, ", ".join(f"{k[len(way) + 1:]}: {v:.0f}/{m:.0f} ms" for k, v, m in x))
        print(f"   {len(x)} of {sum(k.startswith(way + '|') for k in p)} cases, mean error {100 * sum(e) / len(e):.1f}%, largest {100 * max(e):.0f}%" + ("" if way == "gpu" else f" (F: mean at most 10%, largest at most 25%) -> {'PASS' if sum(e) / len(e) <= .1 and max(e) <= .25 else 'FAIL'}"))
