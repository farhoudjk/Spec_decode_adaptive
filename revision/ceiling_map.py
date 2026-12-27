"""Stop rule for step 4 of "when to speculate for MoE". python3 revision/ceiling_map.py   (works with one setup finished, too)

RULE (fixed by the user before any map data): ceiling = the best setting in each test cell against the best single fixed setting,
which is chosen on tuning prompts; mean tok/s gain per setup. If it is below 10% in BOTH setups, the controller (step 4) is not
built. Reported per load and per workload too.
Exact definitions, also from before any map data:
 - fixed setting of a setup: the one with the highest mean, over its 15 tuning cells, of speed / best speed in that cell.
 - gain of a test cell: tok/s of its best setting / tok/s of the fixed setting - 1. A setup's ceiling is the mean over its 15 cells.
Also printed, not used by the rule: the gain in summed tok/s, and the gain when the best setting is picked on one test part and
measured on the other. The plain ceiling picks the winner on the same noisy numbers it is measured on, so it is a little too high."""
import json
import os

import numpy as np

from run_map import OUT, REQS, SIZES, WORK, speed

TEST = ("test0", "test1")


def ceiling(setup):
    rows = [json.loads(l) for l in open(f"{OUT}/raw.{setup}.jsonl")]
    v = {(p, w, n, k): speed(rows, part=TEST if p == "test" else p, work=w, n=n, size=k) for p in ("tune", "test") + TEST for w in WORK for n in REQS for k in SIZES}
    top = lambda p, w, n: max(SIZES, key=lambda k: v[p, w, n, k])
    fixed = max(SIZES, key=lambda k: np.mean([v["tune", w, n, k] / v["tune", w, n, top("tune", w, n)] for w in WORK for n in REQS]))
    gain = {(w, n): v["test", w, n, top("test", w, n)] / v["test", w, n, fixed] - 1 for w in WORK for n in REQS}
    name = lambda k: f"size {k}" if k else "no speculation"
    print(f"\n{setup}: best fixed setting from tuning prompts: {name(fixed)}\n  gain of the best setting over it, %   " + " ".join(f"{n:>5d} req" for n in REQS) + "     mean")
    for w in WORK:
        print(f"  {w:36s}  " + " ".join(f"{100 * gain[w, n]:9.1f}" for n in REQS) + f" {100 * np.mean([gain[w, n] for n in REQS]):8.1f}")
    print(f"  {'mean':36s}  " + " ".join(f"{100 * np.mean([gain[w, n] for w in WORK]):9.1f}" for n in REQS) + f" {100 * np.mean(list(gain.values())):8.1f}")
    total = sum(v["test", w, n, top("test", w, n)] for w, n in gain) / sum(v["test", w, n, fixed] for w, n in gain) - 1
    cross = np.mean([v[b, w, n, top(a, w, n)] / v[b, w, n, fixed] - 1 for a, b in (TEST, TEST[::-1]) for w, n in gain])
    print(f"  CEILING {100 * np.mean(list(gain.values())):.1f}%   (not used by the rule: summed tok/s {100 * total:.1f}%; picked on one test part, measured on the other {100 * cross:.1f}%)")
    return float(np.mean(list(gain.values())))


if __name__ == "__main__":
    full = lambda s: os.path.exists(f"{OUT}/raw.{s}.jsonl") and len({(r["part"], r["size"]) for r in map(json.loads, open(f"{OUT}/raw.{s}.jsonl"))}) == 12
    got = {s: ceiling(s) for s in ("20b", "120b") if full(s)}
    if len(got) == 2:
        print(f"\nSTOP RULE: ceiling {', '.join(f'{s} {100 * g:.1f}%' for s, g in got.items())}: "
              + ("below 10% in both, the controller is NOT built" if max(got.values()) < .10 else "at least 10% in one setup, step 4 stays open if step 3 passes"))
    else:
        print(f"\nSTOP RULE: needs both setups, finished: {list(got) or 'none'}")
