"""Placement test: gpt-oss-20b with its expert layers moved step by step to the CPU.
python3 revision/placement.py run <layers> | extra | report      (LLAMA_SERVER, GGUF as in run_map.py)

RULES, pushed before any CPU placement of 20b was measured. No rescue.
Expert layers on the CPU: 0 (the 20b map rerun with pinned slots), 6, 12, 18, 24 of 24. Run order 12, 24, 6, 18. Same flags as the
120b map (op-offload OFF, --no-host, 8 threads, slots 0..n-1). None, 2, 4, 8 tokens checked; 1, 4, 16 requests; code, chat, QA;
the prompts and parts of the map. 9 cells per placement, 45 in total.
A, crossing. At each placement, take the best drafting size (2, 4 or 8) by mean tuning tok/s. Gain = its mean speed over no
 speculation on the test cells, minus 1. PASS if the gain is >= +5% at 0 layers, <= 0% at 24 layers, and never rises by more than
 3 points from one placement to the next.
B, simple rule. From tuning runs only, at each placement and request count: speed(k) = requests x tokens per step(k) / step time(k),
 with tuning acceptance. Pick the fastest. PASS if the pick is within 5% of the best in >= 41 of 45 test cells AND the best single
 fixed setting over all placements (chosen on tuning) is within 5% in fewer than 41.
C, prediction without measuring. Use step times from 0 and 24 layers only and interpolate linearly for 6, 12 and 18. Predict the
 number of layers where the gain in A reaches zero. PASS if it is within 4 layers of the measured zero point (linear between
 neighbouring placements). If A has no crossing, C is a fail.
Exact definitions, also from before any data:
 - A: mean speed = plain mean of the 9 cells' tok/s; gain = ratio of the two means. The mean of the 9 cell ratios is printed, not judged.
 - B, C: step time = decode time / steps over the whole answer, three workloads together. Tokens per step(k) = 1 + min(accepted, k - 1),
   from the size 8 tuning runs, three workloads together. Best fixed setting = highest mean of speed / best speed in the tuning cells.
 - C: acceptance = the 0 and 24 layer tuning runs together. The gain is computed as in A (best drafting size by mean predicted tok/s over
   1, 4, 16 requests, against no speculation) for every 0.01 layer; the zero point is where it first reaches zero.
 - Crossing = the gain is above zero at 0 layers and reaches zero or less at a later placement.

C2, added after A, B and C were pushed, but before any CPU placement of 20b was measured (Feri, 2026-12-27 11:49 PM Toronto). A, B and C
stay as they are, on the five placements above. One more placement is run in the middle of the gap in which the gain of A reaches
zero: 0-6 -> 3 layers, 6-12 -> 9, 12-18 -> 15, 18-24 -> 21. No crossing -> nothing is run.
C2: the measured zero point is recomputed with the extra placement, same definition. PASS if the unchanged prediction of C is within
2 layers of it. No crossing -> fail."""
import json
import os
import sys

import numpy as np

import run_map as M
from predict_map import accepted, step_ms

LAYERS, REQS, SIZES, WORK, TEST = (0, 6, 12, 18, 24), (1, 4, 16), M.SIZES, M.WORK, ("test0", "test1")
CELLS = [(w, n) for w in WORK for n in REQS]


def load(p):
    path = M.raw("20b", "_fixed") if p == 0 else M.raw("20b", f"_cpu{p}")
    rows = [json.loads(l) for l in open(path)] if os.path.exists(path) else []
    return [r for r in rows if r["n"] in REQS] if len({(r["part"], r["size"]) for r in rows}) == 12 else None


def zero(x, y):
    """first point where y falls from above zero to zero or less, linear between points"""
    for i in range(1, len(x)):
        if y[i - 1] > 0 >= y[i]:
            return x[i - 1] + (x[i] - x[i - 1]) * y[i - 1] / (y[i - 1] - y[i])


def mean_gain(v):
    """v[size] = mean tok/s: best drafting size and its gain"""
    k = max(SIZES[1:], key=lambda z: v[z])
    return k, v[k] / v[0] - 1


def extra(g):
    """the placement in the middle of the gap where the gain reaches zero"""
    return next(((LAYERS[i - 1] + LAYERS[i]) // 2 for i in range(1, len(g)) if g[i - 1] > 0 >= g[i]), None)


def gain_of(rows):
    """test A's drafting size and gain, for one placement"""
    mean = lambda part, k: np.mean([M.speed(rows, part=part, work=w, n=n, size=k) for w, n in CELLS])
    k, _ = mean_gain({z: mean("tune", z) for z in SIZES})
    return k, mean(TEST, k) / mean(TEST, 0) - 1


def report():
    data = {p: r for p in LAYERS if (r := load(p))}
    print("PLACEMENT TEST, gpt-oss-20b on a real server (llama.cpp, A40 + 8 CPU threads), op-offload OFF. Finished placements:", list(data))
    v = {(p, part, w, n, k): M.speed(r, part=TEST if part == "test" else part, work=w, n=n, size=k) for p, r in data.items() for part in ("tune", "test") + TEST for w, n in CELLS for k in SIZES}
    T = {(p, n, k): step_ms([x for x in r if x["part"] == "tune" and x["n"] == n and x["size"] == k], M.GEN - 1) for p, r in data.items() for n in REQS for k in SIZES}
    acc = {(p, n): accepted([x for x in r if x["part"] == "tune" and x["n"] == n and x["size"] == 8], M.GEN) for p, r in data.items() for n in REQS}
    per = lambda a, k: 1 + (np.minimum(a, k - 1).mean() if k else 0)
    gain, good, total, picks = {}, 0, 0, {}
    print("\nTest prompts, output tok/s\nCPU layers  work requests |   none  size 2  size 4  size 8 | best    rule B picks, speed / best")
    for p in data:
        for n in REQS:
            picks[p, n] = max(SIZES, key=lambda k: n * per(acc[p, n], k) / T[p, n, k])
        for w, n in CELLS:
            x = [v[p, "test", w, n, k] for k in SIZES]
            q = v[p, "test", w, n, picks[p, n]] / max(x)
            good, total = good + (q >= .95), total + 1
            print(f"{p:10d}  {w:4s} {n:8d} | " + " ".join(f"{y:7.1f}" for y in x) + f" | size {SIZES[int(np.argmax(x))]}  size {picks[p, n]}  {q:.3f}{'' if q >= .95 else '  MISS'}")
        dev = [abs(v[p, "test0", w, n, k] / v[p, "test1", w, n, k] - 1) for w, n in CELLS for k in SIZES]
        print(f"{'':12s}difference between the two test parts: median {100 * np.median(dev):.1f}%, 90th percentile {100 * np.percentile(dev, 90):.1f}%")
    print("\nms per step (tuning), none / 2 / 4 / 8")
    for p in data:
        print(f"{p:3d} layers  " + "; ".join(f"{n} requests: " + " / ".join(f"{T[p, n, k]:.1f}" for k in SIZES) for n in REQS))
    print("\nA. CPU layers | drafting size from tuning | gain over no speculation, test | per requests 1, 4, 16 | mean of cell ratios")
    for p in data:
        k, _ = mean_gain({z: np.mean([v[p, "tune", w, n, z] for w, n in CELLS]) for z in SIZES})
        m = lambda z, c=CELLS: np.mean([v[p, "test", w, n, z] for w, n in c])
        gain[p] = m(k) / m(0) - 1
        print(f"{p:13d} | size {k} | {100 * gain[p]:+.1f}% | " + ", ".join(f"{100 * (m(k, [(w, n) for w in WORK]) / m(0, [(w, n) for w in WORK]) - 1):+.1f}%" for n in REQS)
              + f" | {100 * np.mean([v[p, 'test', w, n, k] / v[p, 'test', w, n, 0] - 1 for w, n in CELLS]):+.1f}%")
    top = lambda part, p, w, n: max(v[p, part, w, n, z] for z in SIZES)
    fixed = max(SIZES, key=lambda k: np.mean([v[p, "tune", w, n, k] / top("tune", p, w, n) for p in data for w, n in CELLS]))
    fix = {k: sum(v[p, "test", w, n, k] >= .95 * top("test", p, w, n) for p in data for w, n in CELLS) for k in SIZES}
    print(f"B. rule within 5% of the best in {good} of {total} test cells; best single fixed setting (size {fixed}) in {fix[fixed]}; each fixed setting {fix}")
    if len(data) < len(LAYERS):
        print("\nNo verdicts yet: needs all placements", LAYERS)
        return
    g = [gain[p] for p in LAYERS]
    a = g[0] >= .05 and g[-1] <= 0 and all(y - x <= .03 for x, y in zip(g, g[1:]))
    b = good >= 41 and fix[fixed] < 41
    grid = np.arange(0, 24.005, .01)
    ends = {n: np.concatenate([acc[0, n], acc[24, n]]) for n in REQS}
    line = lambda L: mean_gain({k: np.mean([n * per(ends[n], k) / (T[0, n, k] + (T[24, n, k] - T[0, n, k]) * L / 24) for n in REQS]) for k in SIZES})[1]
    got, want = zero(grid, [line(L) for L in grid]), zero(LAYERS, g)
    c = got is not None and want is not None and abs(got - want) <= 4
    show = lambda x: "none" if x is None else f"{x:.1f} layers"
    print(f"C. zero point: predicted {show(got)}, measured {show(want)}; predicted gain at 0, 6, 12, 18, 24 layers: " + ", ".join(f"{100 * line(L):+.1f}%" for L in LAYERS))
    # information only, asked for by Feri after the rules were pushed
    print("   error: " + ("no zero point" if got is None or want is None else f"{got - want:+.1f} layers") + "; gain measured / predicted: " + ", ".join(f"{L} layers {100 * gain[L]:+.1f}% / {100 * line(L):+.1f}%" for L in LAYERS))
    print(f"\nA crossing: {'PASS' if a else 'FAIL'}\nB simple rule: {'PASS' if b else 'FAIL'}\nC prediction: {'PASS' if c else 'FAIL'}")
    e = extra(g)
    if e is None:
        print("C2 stricter prediction: FAIL (no crossing, no extra placement)")
    elif not (r := load(e)):
        print(f"C2: extra placement of {e} layers not finished")
    else:
        k, x = gain_of(r)
        want2 = zero(*zip(*sorted(list(zip(LAYERS, g)) + [(e, x)])))
        print(f"\nC2 (added after A, B and C, before any CPU placement was measured): {e} layers, size {k}, gain {100 * x:+.1f}%; measured zero point now {show(want2)}, predicted {show(got)}")
        print(f"C2 stricter prediction: {'PASS' if got is not None and abs(got - want2) <= 2 else 'FAIL'}")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        p = int(sys.argv[2])
        M.run("20b", False, f"_cpu{p}", p, REQS)
    elif sys.argv[1] == "extra":
        rows = [load(p) for p in LAYERS]
        print(("none" if (e := extra([gain_of(r)[1] for r in rows])) is None else e) if all(rows) else "missing")
    else:
        report()
