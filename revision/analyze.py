"""python3 revision/analyze.py  ->  prints gate G1 (microbenchmark) and G2 (held-out load prediction)."""
import collections
import glob
import json
import os
import re

import numpy as np

import models


def gate1(path):
    data = json.load(open(path))
    gb_per_s = data.get("read_gb_per_s") or 696.0
    pred = models.bandwidth_ms_per_expert(gb_per_s, data.get("expert_bytes") or models.EXPERT_BYTES)
    print(f"G1  measured read bandwidth {gb_per_s:.0f} GB/s, "
          f"expert {(data.get('expert_bytes') or models.EXPERT_BYTES) / 1e6:.1f} MB")
    by_m = collections.defaultdict(list)
    for r in data["rows"]:
        if r.get("skew"):
            continue
        by_m[r["tokens"]].append((r["experts"], r["ms_p50"]))
    print(f"G1  {data['gpu']}: bandwidth prediction {pred * 1e3:.1f} us per extra expert")
    result = {}
    for m, pts in sorted(by_m.items()):
        if len(pts) < 3:
            continue
        e, ms = map(np.array, zip(*sorted(pts)))
        slope = np.polyfit(e, ms, 1)[0]
        result[m] = slope / pred
        print(f"  tokens={m:4d}  measured {slope * 1e3:7.1f} us/expert  measured/predicted {slope / pred:5.2f}"
              f"  ({'within' if abs(slope / pred - 1) <= 0.25 else 'outside'} 25%)")
    if all(r.get("blocks") for r in data["rows"]):
        compare_layer_models(data["rows"], pred)
    return result


def compare_layer_models(rows, pred):
    """Which quantity explains one-layer time? Leave-one-token-count-out error, separately per kernel block size."""
    print("G1b one-layer time, leave-one-token-count-out MAPE (even + skewed routing)")
    for size in sorted({r["block_m"] for r in rows}):
        sub = [r for r in rows if r["block_m"] == size]
        m, e, b, y = (np.array([r[k] for r in sub], float) for k in ("tokens", "experts", "blocks", "ms_p50"))
        feats = {"tokens": [m], "log tokens": [np.log(m)], "experts": [e], "tokens + experts": [m, e],
                 "blocks": [b], "tokens + blocks": [m, b]}
        for name, f in feats.items():
            err = np.concatenate([
                np.abs(models.fit_linear([v[m != h] for v in f], y[m != h])([v[m == h] for v in f]) - y[m == h])
                / y[m == h] for h in np.unique(m)])
            print(f"  block={size:3d} n={len(sub):3d}  {name:17s} {err.mean() * 100:6.1f}")
        X = np.column_stack([np.ones(len(y)), m, b])
        w = np.linalg.lstsq(X, y, rcond=None)[0]
        print(f"  block={size:3d}  fit: {w[0] * 1e3:.0f} us + {w[1] * 1e3:.2f} us/token + {w[2] * 1e3:.1f} us/block"
              f"  (bytes/bandwidth: {pred * 1e3:.1f})")


def load_verify(trace_dir):
    """Cell means per (load, shape); the first 10% of steps of each file is dropped as warm-up."""
    cells = {}
    for path in glob.glob(os.path.join(trace_dir, "*.jsonl.*")):
        tag = re.match(r"D(\d+)_W(\d+)_B(\d+)_rate([\d.]+)\.jsonl", os.path.basename(path))
        rows = [json.loads(line) for line in open(path)]
        rows = [r for r in rows if r["role"] == "target" and r["mode"] == "TARGET_VERIFY" and "experts_per_layer" in r]
        rows = rows[len(rows) // 10:]
        if not tag or not rows:
            continue
        m = np.array([r["tokens"] for r in rows], float)
        cells[tag.group(0)[:-6]] = dict(
            load=(tag.group(3), tag.group(4)), m=m,
            t=m / np.array([r["requests"] for r in rows]),
            e=np.array([np.mean(r["experts_per_layer"]) for r in rows]),
            ms=np.array([r["gpu_ms"] for r in rows]))
    return cells


def gate2(cells):
    """Fit on all loads but one, predict the held-out one, step by step."""
    loads = sorted({c["load"] for c in cells.values()})
    if len(loads) < 2:
        raise SystemExit("G2 needs traces from at least two loads")
    err = collections.defaultdict(list)
    for held in loads:
        tr, te = ({k: np.concatenate([c[k] for c in cells.values() if (c["load"] == held) == flag])
                   for k in ("m", "t", "e", "ms")} for flag in (False, True))
        mape = lambda pred, y: float(np.mean(np.abs(pred - y) / y) * 100)
        err["E: iid, no fit"].append(mape(models.e_iid(te["m"]), te["e"]))
        for name, tree in (("E: tokens only", False), ("E: tokens + tree", True)):
            f = models.fit_footprint(tr["m"], tr["t"], tr["e"], tree)
            err[name].append(mape(f(te["m"], te["t"]), te["e"]))
            if tree:
                lin = models.fit_linear([tr["m"], tr["e"]], tr["ms"])
                err["T: tokens + predicted E"].append(mape(lin([te["m"], f(te["m"], te["t"])]), te["ms"]))
        for name, feat in (("T: tokens", lambda d: [d["m"]]), ("T: log tokens", lambda d: [np.log(d["m"])])):
            err[name].append(mape(models.fit_linear(feat(tr), tr["ms"])(feat(te)), te["ms"]))
    print("G2  mean held-out-load error (MAPE %)")
    out = {k: float(np.mean(v)) for k, v in err.items()}
    for k, v in sorted(out.items()):
        print(f"  {k:28s} {v:6.1f}")
    return out


if __name__ == "__main__":
    if os.path.exists("results_revision/microbench.json"):
        gate1("results_revision/microbench.json")
    cells = load_verify("results_revision/trace")
    if cells:
        gate2(cells)
