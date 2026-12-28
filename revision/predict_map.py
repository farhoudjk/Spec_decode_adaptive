"""Step 3 of "when to speculate for MoE": predict the best setting. python3 revision/predict_map.py   (after run_map.py)

RULES, pushed before any map run.
PASS MARK (fixed by the user): the predicted setting's measured speed is within 5% of the best measured speed in >= 90% of the
 test cells: at least 27 of the 30 (2 setups x 5 request counts x 3 workloads), test prompts only. No rescue.
Startup profile, once per setup, tuning prompts only: every setting at 1, 4 and 16 requests, first 64 output tokens of each
 request. It gives the time of one step T(requests, setting), averaged over the three workloads. 2 and 8 requests are never
 profiled: T is interpolated linearly in the number of requests.
Live acceptance, per test cell: how many drafted tokens were accepted per step in the first 32 output tokens of each request,
 seen by a server that drafts 7 tokens (size 8). A chain's shorter sizes follow from the same numbers: a step of size k yields
 1 + min(accepted, k - 1) tokens. No test speed is used.
Prediction: speed(k) = requests x mean tokens per step(k) / T(requests, k); no speculation yields 1 token per step. Take the
 fastest; ties go to the smaller size. Nothing else is fitted.
Also printed, not judged: the same mark for fixed settings, for the best fixed setting per setup chosen on tuning prompts, and
 for the profile with tuning acceptance in place of live acceptance (is live acceptance needed?)."""
import json
import sys

import numpy as np

from run_map import OUT, REQS, SIZES, WORK, speed

PROFILE, SHORT, LIVE, TEST = (1, 4, 16), 64, 32, ("test0", "test1")


def accepted(rows, tokens):
    """accepted draft tokens of every full step within the first tokens of each request"""
    out = []
    for r in rows:
        for steps in r["steps"]:
            made = 1
            for drafted, ok in steps:
                if made >= tokens:
                    break
                if drafted == r["size"] - 1:
                    out.append(ok)
                made += ok + 1
    return np.array(out)


def step_ms(rows):
    """time of one step: from all requests' first token to the first request's SHORT-th token"""
    t = steps = 0.0
    for r in rows:
        a, b = max(x[0] for x in r["times"]), min(x[SHORT - 1] for x in r["times"])
        t += 1000 * (b - a)
        steps += np.mean([len({v for v in x if a < v <= b}) if not r["size"] else sum_steps(x, s, a, b) for x, s in zip(r["times"], r["steps"])])
    return t / steps


def sum_steps(times, steps, a, b):
    made, n = 1, 0
    for _, ok in steps:
        if made < len(times) and a < times[made] <= b:
            n += 1
        made += ok + 1
    return n


def predict(T, acc, n):
    v = [n * (1 + np.minimum(acc, k - 1).mean() if k else 1) / np.interp(n, PROFILE, [T[p, k] for p in PROFILE]) for k in SIZES]
    return SIZES[int(np.argmax(v))], v


def main():
    good, total, others = 0, 0, {}
    setups = sys.argv[1:] or ["20b", "120b"]  # one setup alone is printed without a verdict: the mark is over all 30 cells
    for setup in setups:
        rows = [json.loads(l) for l in open(f"{OUT}/raw.{setup}.jsonl")]
        pick = lambda **kw: [r for r in rows if all(r[k] in v if isinstance(v, tuple) else r[k] == v for k, v in kw.items())]
        T = {(n, k): step_ms(pick(part="tune", n=n, size=k)) for n in PROFILE for k in SIZES}
        print(f"\n{setup}: ms per step (profile) " + "; ".join(f"{n} requests: " + " / ".join(f"{T[n, k]:.0f}" for k in SIZES) for n in PROFILE))
        fixed = max(SIZES, key=lambda k: np.mean([speed(rows, part="tune", work=w, n=n, size=k) / max(speed(rows, part="tune", work=w, n=n, size=z) for z in SIZES) for w in WORK for n in REQS]))
        print("work requests | predicted  best | speed of predicted / best")
        for w in WORK:
            tuned = accepted(pick(part="tune", work=w, size=8), LIVE)
            for n in REQS:
                v = {k: speed(rows, part=TEST, work=w, n=n, size=k) for k in SIZES}
                best = max(v.values())
                k, _ = predict(T, accepted(pick(part=TEST, work=w, n=n, size=8), LIVE), n)
                good, total = good + (v[k] >= .95 * best), total + 1
                print(f"{w:4s} {n:8d} | size {k}   size {max(v, key=v.get)} | {v[k] / best:.3f}{'' if v[k] >= .95 * best else '  MISS'}")
                for name, z in [(f"always size {z}" if z else "never speculate", z) for z in SIZES] + [("best fixed setting per setup, from tuning", fixed), ("profile with tuning acceptance", predict(T, tuned, n)[0])]:
                    others.setdefault(name, []).append(v[z] / best)
    print(f"\nWithin 5% of the best: {good} of {total} test cells ({100 * good / total:.0f}%), mark 90%")
    for name, x in others.items():
        print(f"  for comparison, {name}: {100 * np.mean(np.array(x) >= .95):.0f}% of cells, mean {np.mean(x):.3f} of the best, worst {min(x):.3f}")
    if len(setups) == 2:
        print(f"STEP 3 PREDICTOR: {'PASS' if good >= .9 * total else 'FAIL'}")
    else:
        print(f"No step 3 verdict: only {setups[0]}, {total} of the 30 cells the mark is defined on")


if __name__ == "__main__":
    main()
