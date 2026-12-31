"""Test 6: judges the rules L1, L2, L3, P, D, K, H of RULES.md from the raw files.   python3 law.py RESULTS_FOLDER H100|L4
Step time = users x tokens per step / speed. The faster of the two runs of a load counts, as in test 3."""
import glob
import gzip
import json
import os
import statistics as st
import sys

RES, WHO = sys.argv[1], sys.argv[2]
HERE, RAM, WORK, REQS = os.path.dirname(os.path.abspath(__file__)), ("cpu", "copy", "cache", "share", "balanced"), ("code", "chat", "qa"), (1, 4, 16)
b = {}
for name in ("test3", "20b_32users", "20b_curve", "20b_big", "20b_drafts", "20b_cache2", "20b_cache4", "20b_3cpu"):
    for f in glob.glob(f"{RES}/{name}/raw.full.jsonl.gz"):
        for line in gzip.open(f, "rt"):
            r = json.loads(line)
            k = name, r["way"], r["size"], r["n"], r["work"], r["part"], r["j"]
            if k not in b or r["decode_tokens"] / r["decode_s"] > b[k]["decode_tokens"] / b[k]["decode_s"]:
                b[k] = {x: r[x] for x in ("decode_tokens", "decode_s", "accepted", "drafted")}
have = {k[0] for k in b}
ok = lambda x: "PASS" if x else "FAIL"


def cell(name, way, size, n, work):
    x = [v for k, v in b.items() if k[:5] == (name, way, size, n, work)]
    speed = sum(v["decode_tokens"] for v in x) / sum(v["decode_s"] for v in x)
    return speed, 1 + (size - 1) * sum(v["accepted"] for v in x) / sum(v["drafted"] for v in x) if size else 1.


def works(name):
    return ("mix",) if name == "20b_big" else WORK


def speed(name, way, size, n):
    return st.mean(cell(name, way, size, n, w)[0] for w in works(name))


def step(name, way, size, n):
    """ms per step, mean of the workloads"""
    return st.mean(1000 * n * c[1] / c[0] for c in (cell(name, way, size, n, w) for w in works(name)))


def solve(a, total, n):
    lo, hi = 0., 1.5
    for _ in range(60):
        m = (lo + hi) / 2
        lo, hi = (m, hi) if a * sum(m ** i for i in range(1, n + 1)) < total else (lo, m)
    return lo


def tokens(n, work):
    """tokens per step for every size, from test 3 (mean of the ways; 2 and 5 drafts between the measured lengths)"""
    t = {z: st.mean(cell("test3", way, z, n, work)[1] for way in RAM) for z in (2, 4, 8)}
    s1 = t[2] - 1
    r = solve(s1, t[4] - t[2], 2)
    s3 = s1 * r * r
    q = solve(s3, t[8] - t[4], 4)
    return t | {0: 1., 3: t[2] + s1 * r, 6: t[4] + s3 * q + s3 * q * q}


if {"20b_curve", "20b_big"} <= have:
    curve = {w: {n: step("20b_curve", w, 0, n) for n in (1, 2, 4, 8, 16)} | ({32: step("20b_32users", w, 0, 32)} if "20b_32users" in have else {}) | {n: step("20b_big", w, 0, n) for n in (64, 128)} for w in ("gpu", *RAM)}
    print("Step time in ms without drafts, by users:")
    for w, c in curve.items():
        print(f"  {w:9s}" + " ".join(f"{n}:{x:.1f}" for n, x in c.items()))
    dev = []
    print("\nL1  the same number of tokens in a step, drafts against more users (1.00 = the same time):")
    for w in ("gpu", *RAM):
        x = [(N, n, z, step("test3", w, z, n) / curve[w][N]) for N, n, z in ((2, 1, 2), (8, 1, 8), (8, 4, 2), (64, 16, 4), (128, 16, 8))]
        print(f"  {w:9s}" + "  ".join(f"{N} tokens ({n} x {z}): {y:.2f}" for N, n, z, y in x))
        dev += [abs(y - 1) for *_, y in x] if w in RAM else []
    print(f"  median difference {100 * st.median(dev):.1f}% (at most 10%), within 20%: {sum(d <= .2 for d in dev)} of {len(dev)} (at least 23) -> {ok(st.median(dev) <= .1 and sum(d <= .2 for d in dev) >= 23)}")

    def T(w, N):
        pts = [n for n in curve[w] if w != "copy" or (n < 32) == (N < 32)]      # copy: below 32 tokens the CPU computes
        lo = max((n for n in pts if n <= N), default=pts[0])
        hi = min((n for n in pts if n > lo and n >= N), default=None)
        if lo == N:
            return curve[w][N]
        if hi is None:
            lo, hi = pts[-2:]
        return curve[w][lo] + (curve[w][hi] - curve[w][lo]) * (N - lo) / (hi - lo)

    tok = {(n, k): tokens(n, k) for n in REQS for k in WORK}
    plan = lambda w, n, z: 1000 * n * st.mean(tok[n, k][z] for k in WORK) / T(w, n * max(z, 1))
if {"20b_curve", "20b_big", "20b_drafts"} <= have:
    true = lambda w, n, z: speed("20b_drafts" if z in (3, 6) else "test3", w, z, n)
    err = [abs(plan(w, n, z) / true(w, n, z) - 1) for w in RAM for n in REQS for z in (3, 6)]
    print(f"\nL2  speed with 2 and 5 drafts, predicted only from runs without drafts and the acceptance: median error {100 * st.median(err):.1f}% (at most 10%), largest {100 * max(err):.0f}% -> {ok(st.median(err) <= .1)}")
    loss, fixed = [], []
    print("\nL3  the best number of drafts chosen from the runs without drafts (chosen / really best, loss):")
    for w in RAM:
        line = []
        for n in REQS:
            t = {z: true(w, n, z) for z in (0, 2, 3, 4, 6, 8)}
            z, top = max(t, key=lambda z: plan(w, n, z)), max(t, key=t.get)
            loss.append(1 - t[z] / t[top])
            fixed.append(1 - t[4] / t[top])
            line.append(f"{n} users: {max(z - 1, 0)}/{max(top - 1, 0)}, {100 * loss[-1]:.1f}%")
        print(f"  {w:9s}" + "   ".join(line))
    print(f"  mean loss {100 * st.mean(loss):.1f}% (at most 5%, and at most half of the loss of always 3 drafts, {100 * st.mean(fixed):.1f}%) -> {ok(st.mean(loss) <= .05 and st.mean(loss) <= st.mean(fixed) / 2)}")
if "20b_drafts" in have:
    pred = json.load(open(f"{HERE}/predictions_2_and_5_drafts.json"))[WHO]
    e = {k: speed("20b_drafts", k.split("|")[0], int(k.split("|")[2]), int(k.split("|")[1])) / v - 1 for k, v in pred.items()}
    print(f"\nP   the stored predictions for 2 and 5 drafts: mean error {100 * st.mean(map(abs, e.values())):.1f}% (at most 5%), largest {100 * max(map(abs, e.values())):.0f}% -> {ok(st.mean(map(abs, e.values())) <= .05)}")
    x = {(w, n): max(speed("20b_drafts", w, z, n) for z in (3, 6)) / max(speed("test3", w, z, n) for z in (0, 2, 4, 8)) - 1 for w in RAM for n in REQS}
    print(f"D   2 or 5 drafts against the best of 0, 1, 3 and 7: " + ", ".join(f"{w} {n}: {100 * y:+.0f}%" for (w, n), y in x.items()) + f"; more than 5% faster in {sum(y > .05 for y in x.values())} of 15 (at most 1) -> {ok(sum(y > .05 for y in x.values()) <= 1)}")
lead = lambda name, base: {n: max(speed(name, "balanced", z, n) for z in (0, 4, 8) if (name, "balanced", z) in {k[:3] for k in b}) / max(speed(s, w, z, n) for s, w in base for z in (0, 4, 8) if (s, w, z) in {k[:3] for k in b}) - 1 for n in REQS}
for name, mib in (("20b_cache2", 1600), ("20b_cache4", 3200)):
    if name in have:
        x = lead(name, ((name, "cache"), ("test3", "cpu"), ("test3", "copy")))
        print(f"K   cache of {mib} MiB, balanced against the best without sharing: " + ", ".join(f"{n} users {100 * y:+.0f}%" for n, y in x.items()) + f"; mean {100 * st.mean(x.values()):+.0f}% (at least +10%) -> {ok(st.mean(x.values()) >= .1)}")
if "20b_3cpu" in have:
    x = lead("20b_3cpu", [("20b_3cpu", w) for w in ("cpu", "copy", "cache")])
    print(f"H   half of the CPUs, balanced against the best without sharing: " + ", ".join(f"{n} users {100 * y:+.0f}%" for n, y in x.items()) + f"; mean {100 * st.mean(x.values()):+.0f}% (at least +10%) -> {ok(st.mean(x.values()) >= .1)}")
print("\nmissing:", ", ".join(sorted({"test3", "20b_32users", "20b_curve", "20b_big", "20b_drafts", "20b_cache2", "20b_cache4", "20b_3cpu"} - have)) or "nothing")
