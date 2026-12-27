"""Replay with tuned MoE kernels for every method.
python3 revision/replay_tuned.py results_revision/tree_gptoss results_revision/kernel_tune.json

PASS MARK (written before the kernel sweep finished):
  "no-experts + joint kernel choice" beats the best baseline by >= 10% accepted tokens/ms at BOTH 1 and 2 req/s.
  Baselines = static, static own-draft, a no-experts, b EcoSpec true-ID, c EVICT, all with the tokens-only tuned kernel.
"perfect acceptance" is an upper limit, not a method. The 0.5 req/s load is reported but not judged.

Clock: verify ms = rest(tokens) + scale * sum over layers of kernel ms(setting, tokens, experts, token blocks).
  Kernel ms per setting comes from the sweep; rest and scale are fitted on verify times measured with SGLang's default.
  Tuned times are therefore predicted, not measured in the server.
Kernel choices (nearest entry is used, as SGLang does):
  default   SGLang's built-in rule        tokens   best setting per token count
  joint     best setting per (tokens, experts of that layer); choosing cost not charged
  Both tables are chosen on routings of the tuning split. "joint ceiling" picks the best setting for every single layer
  from its exact expert loads: no table can do better, so it bounds the joint idea.
Rules, splits and policies are those of replay.py. Each policy plans with a clock refitted to its own kernel."""
import argparse
import collections
import glob
import json
import multiprocessing as mp
import os
import re

import numpy as np

import replay as R
from replay import G


class Kernel:
    """ms of one layer's MoE kernel per setting: non-negative fit on [1, tokens, experts, blocks] over the sweep's cells."""

    def __init__(self, path):
        import sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "hooks")); from rev_bench import forced_ids
        d = json.load(open(path))
        k, ne = d.get("top_k", 4), d.get("n_experts", 32)
        load = lambda m, e, s: np.bincount(np.array(forced_ids(m, e, k, ne, skew=s)).ravel(), minlength=ne)
        self.rows = collections.defaultdict(list)  # setting -> [(tokens, loads, ms)]
        finals = collections.defaultdict(set)
        for r in d["confirm"]:
            m, c = r["tokens"], load(r["tokens"], r["experts"], r["skew"])
            if r["setting"] is None:
                self.rows["low" if m <= ne else "high"].append((m, c, float(np.median(r["ms"]))))
            else:
                finals[m].add(tuple(r["setting"]))
        for s in d["screen"]:
            for m, e, sk, t in s["ms"]:
                self.rows[tuple(s["setting"])].append((m, load(m, e, sk), t))
        self.ne, self.sizes = ne, np.array(sorted(finals))
        self.finals = {m: sorted(q) for m, q in finals.items()}
        self.fit, self.err = {}, {}
        used = {"low", "high"} | {q for v in finals.values() for q in v}
        for q in used:
            X = np.array([self.features(q, m, c[None])[0] for m, c, _ in self.rows[q]])
            y = np.array([t for *_, t in self.rows[q]])
            self.fit[q] = nnls(X / y[:, None], np.ones(len(y)))
            self.err[q] = float(np.mean(np.abs(X @ self.fit[q] / y - 1)))
        self.table = {"tokens": {}, "joint": {}}

    def block_m(self, q):
        return {"low": 16, "high": 64}.get(q) or q[0]

    def features(self, q, m, cnt):
        return np.stack([np.ones(len(cnt)), np.full(len(cnt), m), (cnt > 0).sum(1), -(-cnt // self.block_m(q)).sum(1)], 1).astype(float)

    def layer_ms(self, q, m, cnt):
        return self.features(q, m, cnt) @ self.fit[q]

    def near(self, m):
        return int(self.sizes[np.argmin(np.abs(self.sizes - m))])

    def bin(self, e):
        return np.clip((np.asarray(e) + 1) // 4, 1, 8)  # expert bins of 4

    def learn(self, samples):
        """samples: [(m, cnt[layers, experts])] from the tuning split"""
        tok, joint = collections.defaultdict(lambda: 0.0), collections.defaultdict(lambda: 0.0)
        for m, cnt in samples:
            z = self.near(m); b = self.bin((cnt > 0).sum(1))
            T = np.stack([self.layer_ms(q, m, cnt) for q in self.finals[z]])
            tok[z] = tok[z] + T.sum(1)
            for x in np.unique(b):
                joint[z, int(x)] = joint[z, int(x)] + T[:, b == x].sum(1)
        self.table["tokens"] = {z: self.finals[z][int(np.argmin(v))] for z, v in tok.items()}
        self.table["joint"] = {x: self.finals[x[0]][int(np.argmin(v))] for x, v in joint.items()}

    def ms(self, mode, m, cnt):
        """summed over layers"""
        z = self.near(m)
        if mode == "default":
            return self.layer_ms("low" if m <= self.ne else "high", m, cnt).sum()
        if mode == "ceiling":
            return np.min([self.layer_ms(q, m, cnt) for q in self.finals[z]], 0).sum()
        whole = self.table["tokens"].get(z, self.finals[z][0])
        if mode == "tokens":
            return self.layer_ms(whole, m, cnt).sum()
        qs = [self.table["joint"].get((z, int(x)), whole) for x in self.bin((cnt > 0).sum(1))]
        T = {q: self.layer_ms(q, m, cnt) for q in set(qs)}
        return sum(T[q][l] for l, q in enumerate(qs))


def check_real(kernel, path):
    """Kernel model against timings of real routings (never used in the fit)."""
    d, z = json.load(open(path)), os.path.join(os.path.dirname(path), "kernel_tune_real.npz")
    if not d["real"]:
        return
    z = np.load(z); names, rows = sorted(z.files), []
    for r in d["real"]:
        cnt = np.bincount(z[names[r["index"]]].astype(int).ravel(), minlength=kernel.ne)[None]
        m = r["tokens"]
        got = {tuple(q) if q else None: t for q, t in r["ms"]}
        pred = {q: float(kernel.layer_ms(q or ("low" if m <= kernel.ne else "high"), m, cnt)[0]) for q in got}
        rows.append((pred[None] / got[None], np.mean([pred[q] / got[q] for q in got if q]),
                     min(got.values()) / got[min(pred, key=pred.get)], got[None] / min(got.values())))
    a = np.array(rows)
    print(f"real routings ({len(a)}): kernel model error default {100 * np.mean(abs(a[:, 0] - 1)):.1f}% (bias {100 * (a[:, 0].mean() - 1):+.1f}%), "
          f"tuned {100 * np.mean(abs(a[:, 1] - 1)):.1f}% (bias {100 * (a[:, 1].mean() - 1):+.1f}%); model's pick reaches "
          f"{100 * a[:, 2].mean():.1f}% of the best measured speed; best/default speed x{a[:, 3].mean():.2f}")


def nnls(X, y):
    keep = list(range(X.shape[1]))
    while True:  # drop the most negative term until all are >= 0
        w = np.linalg.lstsq(X[:, keep], y, rcond=None)[0]
        if (w >= 0).all():
            out = np.zeros(X.shape[1]); out[keep] = w
            return out
        keep.pop(int(np.argmin(w)))


def loads(s, sel, ne):
    ids = s.ids[sel].astype(int)  # (m, layers, k)
    L = ids.shape[1]
    flat = (ids + ne * np.arange(L)[None, :, None])[ids >= 0]
    return np.bincount(flat, minlength=L * ne).reshape(L, ne)


class Verify:
    def __init__(self, kernel, steps):
        self.k = kernel
        T = np.array([kernel.ms("default", s.m, loads(s, np.ones((s.n, s.N), bool), kernel.ne)) for s in steps])
        m = np.array([s.m for s in steps], float); y = np.array([s.verify_ms for s in steps])
        self.w = np.linalg.lstsq(np.stack([np.ones_like(m), m, T], 1), y, rcond=None)[0]

    def ms(self, mode, m, cnt):
        return float(self.w[0] + self.w[1] * m + self.w[2] * self.k.ms(mode, m, cnt))


def subtrees(steps, rng):
    for s in steps:
        for k in rng.choice([1, 2, 3, 4, 6, 8, 12, 16, 24, 32], 4, replace=False):
            if k <= s.N:
                yield s, R.static(s, s.score, int(k))


def judge(s, sel, mode, saved=0.0):
    assert sel[:, 0].all()
    cnt = loads(s, sel, G["ne"])
    t = G["verify"].ms(mode, int(sel.sum()), cnt) + max(0.0, s.other_ms - saved)
    return float((s.acc & sel).sum()), t, int(sel.sum()), float((cnt > 0).sum(1).mean())


def one(i):
    s, res = G["steps"][i], {}
    P = G["calib"](s)
    guess = R.masks(G["table"].ids(s.token), G["ne"])
    for mode in ("default", "tokens"):
        clock, out = G["plan"][mode], {}
        for k in G["ks"]:
            out["static", k] = R.static(s, P, k)
        out["a no-experts",] = R.no_experts(s, P, clock)
        for key, x in R.ecospec(s, P, s.true, G["gammas"]).items():
            out[("b EcoSpec true-ID",) + key] = x
        out["c EVICT",] = R.evict(s, P, clock)
        out["d free-ride true-ID",] = R.free_ride(s, P, s.true, clock)
        out["e free-ride table-ID",] = R.free_ride(s, P, guess, clock)
        if mode == "tokens":
            out["perfect acceptance",] = R.no_experts(s, s.acc * 1.0, clock)
        for k, v in out.items():
            res[(mode,) + k] = judge(s, v, mode)
        for shape in G["draft"].fit:
            for k in G["ks"]:
                if k <= shape[1]:
                    res[mode, "static own-draft", f"D{shape[0]}", f"N{shape[1]}", k] = judge(
                        s, R.static_shape(s, P, shape[0], k), mode, G["draft"].saving(shape, G["pool"], s.n))
    for mode in ("joint", "ceiling"):
        res[mode, "a + joint kernel" if mode == "joint" else "a + joint ceiling"] = judge(
            s, R.no_experts(s, P, G["plan"][mode]), mode)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir"); ap.add_argument("kernels")
    ap.add_argument("--n-experts", type=int, default=32)
    ap.add_argument("--max-steps", type=int, default=400)
    a = ap.parse_args()
    G["ne"], G["ks"], G["gammas"] = a.n_experts, [1, 2, 3, 4, 6, 8, 12, 16, 24, 32], [1, 2, 3, 4, 5, 6, 8, 12, 16]
    cells, shapes = {}, {}
    for path in sorted(glob.glob(os.path.join(a.dir, "*.pkl.*"))):
        kind, d, w, n, rate = re.match(r"(pool|calib|table)_D(\d+)_W(\d+)_N(\d+)_rate([\d.]+)\.pkl", os.path.basename(path)).groups()
        cells[kind, int(n), float(rate)] = v = R.read(path)[1][5:]
        shapes.setdefault((int(d), int(n)), []).extend(v)
    G["draft"], G["pool"] = R.DraftTime(shapes), max(shapes, key=lambda x: x[1])
    tab = [r for k, v in cells.items() if k[0] == "table" for r in v]
    G["table"] = R.Table(tab, a.n_experts, tab[0]["experts"].shape[-1])

    def build(rows):
        rows = [rows[i] for i in np.unique(np.linspace(0, len(rows) - 1, min(a.max_steps, len(rows))).astype(int))]
        out = []
        for r in rows:
            s = R.Step(r, a.n_experts)
            s.ids = r["experts"].reshape(s.n, s.N, *r["experts"].shape[1:])
            out.append(s)
        return out

    split = {k: (build(v[:len(v) // 3]), build(v[len(v) // 3:])) if k[0] == "pool" else (build(v), [])
             for k, v in cells.items() if k[0] != "table"}
    tune = [s for tu, _ in split.values() for s in tu]
    kernel = Kernel(a.kernels)
    G["verify"] = V = Verify(kernel, tune)
    sub = [(s, sel, loads(s, sel, a.n_experts)) for s, sel in subtrees(
        [s for k, (tu, _) in split.items() if k[0] == "pool" for s in tu], np.random.default_rng(0))]
    kernel.learn([(int(x.sum()), c) for _, x, c in sub])
    m, n = np.array([x.sum() for _, x, _ in sub]), np.array([s.n for s, *_ in sub])
    E = np.array([(c > 0).sum(1).mean() for *_, c in sub])
    G["plan"] = {}
    for mode in ("default", "tokens", "joint", "ceiling"):
        y = np.array([V.ms(mode, int(x.sum()), c) for _, x, c in sub])
        G["plan"][mode] = c = R.Clock(m, n, E, y, a.n_experts)
        print(f"planning clock {mode:8s} error: tokens {100 * np.mean(abs(c.tokens(m, n) / y - 1)):.1f}%, "
              f"tokens + experts {100 * np.mean(abs(c.experts(m, E) / y - 1)):.1f}%;  mean verify on tuning sub-trees {y.mean():.1f} ms")
    check_real(kernel, a.kernels)
    print(f"kernel fit error, mean over settings {100 * np.mean(list(kernel.err.values())):.1f}%, default "
          f"{100 * kernel.err['low']:.1f}/{100 * kernel.err['high']:.1f}%;  verify = {V.w[0]:.2f} + {V.w[1]:.4f} m + {V.w[2]:.3f} * kernel")
    print("tokens-only table:", dict(sorted(kernel.table["tokens"].items())))
    verdict = {}
    for key in sorted(k for k in split if k[0] == "pool"):
        tu, te = split[key]
        full = lambda s: V.ms("default", s.m, loads(s, np.ones((s.n, s.N), bool), a.n_experts))
        err = 100 * np.mean([abs(full(s) - s.verify_ms) / s.verify_ms for s in te])
        G["calib"] = R.Calib(np.concatenate([s.score[:, 1:].ravel() for s in tu]), np.concatenate([s.acc[:, 1:].ravel() for s in tu]))
        res = {}
        for name, steps in (("tune", tu), ("test", te)):
            G["steps"] = steps
            with mp.get_context("fork").Pool(min(32, os.cpu_count())) as pool:
                res[name] = pool.map(one, range(len(steps)), chunksize=4)
        rate = lambda rows, k: sum(r[k][0] for r in rows) / sum(r[k][1] for r in rows)
        pick = {}
        for k in res["tune"][0]:
            if k[:2] not in pick or rate(res["tune"], k) > rate(res["tune"], pick[k[:2]]):
                pick[k[:2]] = k
        rows = res["test"]; r = {x: rate(rows, k) for x, k in pick.items()}
        top = max((x for x in r if x[0] == "tokens" and x[1][0] in "sabc"), key=r.get)
        print(f"\n== rate {key[2]}  test steps {len(te)}  requests/step {np.mean([s.n for s in te]):.1f}  clock error {err:.1f}%"
              f"  bad paths {sum(int(s.acc.sum() != s.accept_len.sum()) for s in tu + te)}")
        print(f"   {'method':22s}{'budget':18s} tok/ms default   tok/ms tuned   kernel gain   tree     E   vs best baseline [95%]")
        rng, blocks = np.random.default_rng(0), np.array_split(np.arange(len(rows)), max(5, len(rows) // 20))
        nreq = sum(s.n for s in te)
        for x, k in pick.items():
            if x[0] == "default":
                continue
            boot = []
            for _ in range(500):
                sub_ = [rows[i] for b in rng.integers(0, len(blocks), len(blocks)) for i in blocks[b]]
                boot.append(rate(sub_, k) / rate(sub_, pick[top]) - 1)
            lo, hi = 100 * np.percentile(boot, [2.5, 97.5])
            d = r.get(("default", x[1]))
            print(f"   {x[1]:22s}{str(k[2:]):18s} {d or float('nan'):14.4f} {r[x]:14.4f} {100 * (r[x] / d - 1) if d else float('nan'):+12.1f}%"
                  f" {sum(q[k][2] for q in rows) / nreq:6.1f} {np.mean([q[k][3] for q in rows]):5.1f}"
                  f"   {100 * (r[x] / r[top] - 1):+6.1f}% [{lo:+.1f}, {hi:+.1f}]")
        g = r["joint", "a + joint kernel"] / r[top] - 1
        print(f"   best baseline = {top[1]};  joint {100 * g:+.1f}%")
        if key[2] in (1.0, 2.0):
            verdict[key[2]] = bool(g >= .10)
    print(f"\nJOINT KERNEL CHOICE: {'PASS' if len(verdict) == 2 and all(verdict.values()) else 'FAIL'}  {verdict}")


if __name__ == "__main__":
    main()
