"""Offline replay of real verified trees. python3 revision/replay.py results_revision/tree_gptoss [--n-experts 32]

PASS MARKS (written before any tree trace was collected):
  D: free-ride with true expert IDs beats the best of (static, a, b, c) by >= 10% accepted tokens/ms at EVERY load.
  E: free-ride with table-guessed IDs keeps >= half of D's gain over that same best baseline at EVERY load.

Rules
- Only sub-trees of trees that were really verified. Greedy decoding makes the accepted path unique, so a sub-tree
  yields 1 + (accepted nodes it contains). Nothing about acceptance is simulated.
- Every policy is judged by the same clock: verify time fitted on measured (tokens, true distinct experts), plus the
  draft/other time actually measured in that step (the full tree is always drafted).
- First third of each pool cell = tuning (probability calibration, EcoSpec budget, time fits). Rest = test.
- Static is reported twice. "static" (old) pays the largest tree's draft time. "static own-draft" (new) is a real launch
  shape: only nodes that shape could draft (depth <= D), paying the draft time measured for that shape's own cells.
  Verdicts are printed for both baselines sets; the pass marks themselves are unchanged.
- EcoSpec (b) gets its strongest form: true IDs, batch-wide buffer, best budget per load, best of two budget styles.
Limits: selection time is not charged; later states are those of the full tree, not of the policy."""
import argparse
import glob
import multiprocessing as mp
import os
import pickle
import re

import numpy as np

LOADS_MIN_STEPS = 60


def read(path):
    reqs, steps = {}, []
    with open(path, "rb") as f:
        while True:
            try:
                r = pickle.load(f)
            except (EOFError, pickle.UnpicklingError):
                break
            if "request" in r:
                reqs[r["request"]] = r["prompt_ids"]
            elif "experts" in r:
                steps.append(r)
    return reqs, steps


def parents(child, sibling):
    par = np.full(child.shape, -1, int)
    for r in range(child.shape[0]):
        for u in range(child.shape[1]):
            c = child[r, u]
            while c >= 0:
                par[r, c] = u
                c = sibling[r, c]
    return par


def masks(ids, n_experts):
    """(..., layers, k) ids -> (..., layers, words) uint64 bit sets"""
    words = (n_experts + 63) // 64
    out = np.zeros(ids.shape[:-1] + (words,), np.uint64)
    for j in range(ids.shape[-1]):
        i = ids[..., j].astype(int)
        for w in range(words):
            out[..., w] |= np.where((i >= 0) & (i // 64 == w), np.uint64(1) << (i % 64).astype(np.uint64), np.uint64(0))
    return out


class Step:
    """One speculative step in replay form. n requests, N tree nodes each (node 0 = mandatory root)."""

    def __init__(self, r, n_experts):
        self.n, self.N = r["child"].shape
        n, N = self.n, self.N
        self.par = parents(r["child"], r["sibling"])
        self.token = r["token"].reshape(n, N)
        ex = r["experts"].reshape(n, N, *r["experts"].shape[1:])
        self.L = ex.shape[2]
        self.true = masks(ex, n_experts)
        self.score = np.concatenate([np.ones((n, 1)), r["score"]], 1)
        self.anc = np.zeros((n, N, N), bool)  # anc[r, v, u]: u is v or an ancestor of v
        for q in range(n):
            for v in range(N):  # parents precede children
                if self.par[q, v] >= 0:
                    self.anc[q, v] = self.anc[q, self.par[q, v]]
                self.anc[q, v, v] = True
        self.acc = np.zeros((n, N), bool)
        for q in range(n):
            k = int(r["accept_len"][q])
            idx = r["accept_index"][q, :k] - q * N
            self.acc[q, idx[(idx >= 0) & (idx < N)]] = True
        self.accept_len = r["accept_len"].astype(int)
        self.verify_ms, self.other_ms = r["verify_ms"], max(0.0, r["step_ms"] - r["verify_ms"])
        self.E = union(self.true.reshape(n * N, self.L, -1))
        self.m, self.queue = n * N, len(r["queue"] or [])
        self.depth = self.anc.sum(2) - 1


def union(mask):
    """mean distinct experts per layer of a set of token masks"""
    return np.bitwise_count(np.bitwise_or.reduce(mask, 0)).sum() / mask.shape[1]


class Clock:
    """Verify time. With experts: [1, m, E, h, hE]. Without: [1, m, log m, log(m/n), h, h log m]; h = kernel regime."""

    def __init__(self, m, n, E, ms, thr):
        self.thr = thr
        self.we = np.linalg.lstsq(self._fe(m, E), ms, rcond=None)[0]
        self.wn = np.linalg.lstsq(self._fn(m, n), ms, rcond=None)[0]

    def _fe(self, m, E):
        m, E = np.broadcast_arrays(np.asarray(m, float), np.asarray(E, float))
        h = (m > self.thr) * 1.0
        return np.stack([np.ones_like(m), m, E, h, h * E], -1)

    def _fn(self, m, n):
        m, n = np.broadcast_arrays(np.asarray(m, float), np.asarray(n, float))
        h = (m > self.thr) * 1.0
        return np.stack([np.ones_like(m), m, np.log(m), np.log(m / n), h, h * np.log(m)], -1)

    def experts(self, m, E):
        return np.maximum(self._fe(m, E) @ self.we, 1.0)

    def tokens(self, m, n):
        return np.maximum(self._fn(m, n) @ self.wn, 1.0)

    def slopes(self, m):  # ms per token, ms per (layer-mean) expert
        return max(self.we[1], 1e-3), max(self.we[2] + (self.we[4] if m > self.thr else 0), 1e-3)


def static(s, P, k):
    sel = np.zeros((s.n, s.N), bool)
    order = np.argsort(-P, 1, kind="stable")
    np.put_along_axis(sel, order[:, :k], True, 1)
    return sel


class DraftTime:
    """Draft + other ms of a launch shape (depth, tree tokens) as a line in requests per step, fitted to per-n medians."""

    def __init__(self, cells):
        self.fit = {}
        for shape, steps in cells.items():
            n = np.array([len(r["rids"]) for r in steps]); y = np.array([r["step_ms"] - r["verify_ms"] for r in steps])
            u = np.array([v for v in np.unique(n) if (n == v).sum() >= 5])
            med = np.array([np.median(y[n == v]) for v in u]); w = np.sqrt([(n == v).sum() for v in u])
            self.fit[shape] = np.polyfit(u, med, 1, w=w) if len(u) > 1 else np.array([0.0, med[0]])

    def ms(self, shape, n):
        return float(np.polyval(self.fit[shape], n))

    def saving(self, shape, pool, n):
        """ms this shape saves per step against the pool's tree; the step keeps its own measured noise."""
        return self.ms(pool, n) - self.ms(shape, n)


def static_shape(s, P, depth, k):
    return static(s, np.where(s.depth <= depth, P, -1.0), k)


def no_experts(s, P, clock):
    flat = P.copy(); flat[:, 0] = 9
    order = np.argsort(-flat.ravel(), kind="stable")
    A = s.n + np.concatenate([[0], np.cumsum(P.ravel()[order[s.n:]])])
    m = s.n + np.arange(len(A))
    k = int(np.argmax(A / (clock.tokens(m, s.n) + s.other_ms)))
    sel = np.zeros(s.n * s.N, bool)
    sel[order[:s.n + k]] = True
    return sel.reshape(s.n, s.N)


def evict(s, P, clock):
    k = np.arange(1, s.N + 1)
    cost = clock.tokens(s.n * k, s.n) + s.other_ms
    sel = np.zeros((s.n, s.N), bool)
    order = np.argsort(-P, 1, kind="stable")
    for q in range(s.n):
        best = int(np.argmax(np.cumsum(P[q, order[q]]) / cost)) + 1
        sel[q, order[q, :best]] = True
    return sel


def path_masks(s, mask):
    out = mask.copy()
    for q in range(s.n):
        for v in range(1, s.N):
            out[q, v] |= out[q, s.par[q, v]]
    return out


def ecospec(s, P, mask, gammas):
    """Alg. 1 with a buffer shared by the batch. Returns {(style, gamma): selection}."""
    path, res = path_masks(s, mask), {}
    for style in ("quota", "global"):
        sel = np.zeros((s.n, s.N), bool); sel[:, 0] = True
        buf = np.bitwise_or.reduce(mask[:, 0], 0)
        gmax = max(gammas)
        if style == "quota":
            snaps = {}
            for g in gammas:  # each budget is its own run
                sel_g, buf_g = sel.copy(), buf.copy()
                while (sel_g.sum(1) < g).any():
                    d = np.bitwise_count(path & ~buf_g).sum((-1, -2))
                    sc = np.where(sel_g | (sel_g.sum(1) >= g)[:, None], -1, P / (d + 1e-6))
                    q, v = np.unravel_index(np.argmax(sc), sc.shape)
                    new = s.anc[q, v] & ~sel_g[q]
                    sel_g[q] |= new; buf_g |= path[q, v]
                snaps[g] = sel_g
        else:
            snaps, left = {}, sorted(gammas)
            while left:
                while left and sel.sum() >= left[0] * s.n:
                    snaps[left.pop(0)] = sel.copy()
                if not left:
                    break
                d = np.bitwise_count(path & ~buf).sum((-1, -2))
                sc = np.where(sel, -1, P / (d + 1e-6))
                q, v = np.unravel_index(np.argmax(sc), sc.shape)
                sel[q] |= s.anc[q, v]; buf |= path[q, v]
        res.update({(style, g): x for g, x in snaps.items()})
    return res


def free_ride(s, P, mask, clock):
    """Start from the mandatory roots; add the path with the most expected tokens per extra ms; keep the best point."""
    path = path_masks(s, mask)
    sel = np.zeros((s.n, s.N), bool); sel[:, 0] = True
    buf = np.bitwise_or.reduce(mask[:, 0], 0)
    e_of = lambda b: np.bitwise_count(b).sum() / s.L
    best_rate, best = s.n / (clock.experts(s.n, e_of(buf)) + s.other_ms), sel.copy()
    A = float(s.n)
    while not sel.all():
        de = np.bitwise_count(path & ~buf).sum((-1, -2)) / s.L
        un = ~sel
        gain = np.einsum("qvu,qu->qv", s.anc, P * un)
        dm = np.einsum("qvu,qu->qv", s.anc.astype(np.int32), un.astype(np.int32))
        cm, ce = clock.slopes(sel.sum() + 1)
        with np.errstate(invalid="ignore"):  # 0/0 only on nodes already selected
            ratio = np.where(sel, -1, gain / (cm * dm + ce * de))
        q, v = np.unravel_index(np.argmax(ratio), ratio.shape)
        if ratio[q, v] < 0.4 * best_rate:
            break
        A += gain[q, v]
        sel[q] |= s.anc[q, v]; buf |= path[q, v]
        rate = A / (clock.experts(sel.sum(), e_of(buf)) + s.other_ms)
        if rate > best_rate:
            best_rate, best = rate, sel.copy()
    return best


def judge(s, sel, clock, saved_ms=0.0):
    assert sel[:, 0].all()
    E = union(s.true[sel])
    return float((s.acc & sel).sum()), float(clock.experts(sel.sum(), E) + max(0.0, s.other_ms - saved_ms)), int(sel.sum()), float(E)


class Calib:
    """Draft score -> acceptance probability of a node (monotone, binned on tuning steps)."""

    def __init__(self, score, hit):
        o = np.argsort(score); x, y = score[o], hit[o].astype(float)
        bins = np.array_split(np.arange(len(x)), min(40, max(2, len(x) // 200)))
        self.x = np.array([x[b].mean() for b in bins]); p = [[y[b].mean(), len(b)] for b in bins]
        st = []
        for v, w in p:  # pool adjacent violators
            st.append([v, w, 1])
            while len(st) > 1 and st[-2][0] > st[-1][0]:
                b = st.pop(); a = st.pop()
                st.append([(a[0] * a[1] + b[0] * b[1]) / (a[1] + b[1]), a[1] + b[1], a[2] + b[2]])
        self.y = np.concatenate([[v] * c for v, _, c in st])

    def __call__(self, s):
        p = np.interp(s.score, self.x, self.y) + 1e-9 * s.score
        p[:, 0] = 1
        for v in range(1, s.N):  # a child is never likelier than its parent
            p[:, v] = np.minimum(p[:, v], p[np.arange(s.n), s.par[:, v]])
        return p


class Table:
    """token id -> most frequent experts per layer, from disjoint prompts. Unseen token: globally frequent experts."""

    def __init__(self, steps, n_experts, k):
        tok = np.concatenate([r["token"].ravel() for r in steps])
        ex = np.concatenate([r["experts"] for r in steps]).astype(int)
        self.k, self.ne, L = k, n_experts, ex.shape[1]
        def top(rows):
            cnt = np.zeros((L, n_experts))
            for l in range(L):
                cnt[l] = np.bincount(rows[:, l].ravel(), minlength=n_experts)
            return np.argsort(-cnt, 1, kind="stable")[:, :k]
        self.default = top(ex)
        o = np.argsort(tok, kind="stable"); u, start = np.unique(tok[o], return_index=True)
        self.map = {int(t): top(ex[g]) for t, g in zip(u, np.split(o, start[1:]))}

    def ids(self, token):
        return np.stack([self.map.get(int(t), self.default) for t in token.ravel()]).reshape(*token.shape, -1, self.k)


G = {}


def one(i):
    s = G["steps"][i]
    P, clock = G["calib"](s), G["clock"]
    guess = masks(G["table"].ids(s.token), G["ne"]) if G["table"] else None
    out = {("static", k): static(s, P, k) for k in G["ks"] if k <= s.N}
    out[("a no-experts",)] = no_experts(s, P, clock)
    for key, x in ecospec(s, P, s.true, [k for k in G["gammas"] if k <= s.N]).items():
        out[("b EcoSpec true-ID",) + key] = x
    out[("c EVICT",)] = evict(s, P, clock)
    out[("d free-ride true-ID",)] = free_ride(s, P, s.true, clock)
    if guess is not None:
        out[("e free-ride table-ID",)] = free_ride(s, P, guess, clock)
        for key, x in ecospec(s, P, guess, [k for k in G["gammas"] if k <= s.N]).items():
            out[("b' EcoSpec table-ID",) + key] = x
    res = {k: judge(s, v, clock) for k, v in out.items()}
    for (d, n), pool in ((x, G["pool"]) for x in G["draft"].fit):
        for k in G["ks"]:
            if k <= n:
                res[("static own-draft", f"D{d}", f"N{n}", k)] = judge(
                    s, static_shape(s, P, d, k), clock, G["draft"].saving((d, n), pool, s.n))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--n-experts", type=int, default=32)
    ap.add_argument("--max-steps", type=int, default=400, help="steps replayed per load and split")
    a = ap.parse_args()
    cells, by_shape = {}, {}
    for path in sorted(glob.glob(os.path.join(a.dir, "*.pkl.*"))):
        m = re.match(r"(pool|calib|table)_D(\d+)_W(\d+)_N(\d+)_rate([\d.]+)\.pkl", os.path.basename(path))
        cells[m.group(1), int(m.group(4)), float(m.group(5))] = read(path)[1][5:]
        by_shape.setdefault((int(m.group(2)), int(m.group(4))), []).extend(cells[m.group(1), int(m.group(4)), float(m.group(5))])
    G["draft"], G["pool"] = DraftTime(by_shape), max(by_shape, key=lambda x: x[1])
    print("draft+other ms at 1/4/8/16 requests:", {f"D{d}N{n}": [round(G["draft"].ms((d, n), q), 1) for q in (1, 4, 8, 16)]
                                                   for d, n in by_shape})
    raw = {k: [r for r in v] for k, v in cells.items() if k[0] != "table"}
    split = {k: (v[:len(v) // 3], v[len(v) // 3:]) for k, v in raw.items()}
    thin = lambda v: [v[i] for i in np.unique(np.linspace(0, len(v) - 1, min(a.max_steps, len(v))).astype(int))]
    build = lambda v: [Step(r, a.n_experts) for r in v]
    fit = [s for k, (tu, te) in split.items() for s in build(thin(tu if k[0] == "pool" else raw[k]))]
    clock = Clock(np.array([s.m for s in fit]), np.array([s.n for s in fit]), np.array([s.E for s in fit]),
                  np.array([s.verify_ms for s in fit]), a.n_experts)
    G["clock"], G["ne"] = clock, a.n_experts
    G["ks"], G["gammas"] = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32], [1, 2, 3, 4, 5, 6, 8, 12, 16]
    tab = [r for k, v in cells.items() if k[0] == "table" for r in v]
    G["table"] = Table(tab, a.n_experts, tab[0]["experts"].shape[-1]) if tab else None
    print(f"clock: {np.round(clock.we, 3)} (1, m, E, h, hE)")
    verdict = {v: ([], []) for v in ("old static", "new static")}
    for key in sorted(k for k in split if k[0] == "pool"):
        tu, te = (build(thin(v)) for v in split[key])
        if len(te) < LOADS_MIN_STEPS:
            print("too few steps", key, len(te)); continue
        wrong = [int(s.acc.sum() != s.accept_len.sum()) for s in tu + te]
        err = np.mean([abs(clock.experts(s.m, s.E) - s.verify_ms) / s.verify_ms for s in te]) * 100
        G["calib"] = Calib(np.concatenate([s.score[:, 1:].ravel() for s in tu]),
                           np.concatenate([s.acc[:, 1:].ravel() for s in tu]))
        res = {}
        for name, steps in (("tune", tu), ("test", te)):
            G["steps"] = steps
            with mp.get_context("fork").Pool(min(32, os.cpu_count())) as pool:
                res[name] = pool.map(one, range(len(steps)), chunksize=4)
        rate = lambda rows, k: sum(r[k][0] for r in rows) / sum(r[k][1] for r in rows)
        pick = {}
        for k in res["tune"][0]:
            if k[0] not in pick or rate(res["tune"], k) > rate(res["tune"], pick[k[0]]):
                pick[k[0]] = k
        rows = res["test"]
        if G["table"]:
            hit = np.mean([np.bitwise_count(masks(G["table"].ids(s.token), a.n_experts) & s.true).sum()
                           / np.bitwise_count(s.true).sum() for s in te[::10]])
        print(f"\n== rate {key[2]}  tree {key[1]}  test steps {len(te)}  requests/step {np.mean([s.n for s in te]):.1f}"
              f"  queued {np.mean([s.queue for s in te]):.1f}  clock error {err:.1f}%  bad paths {sum(wrong)}"
              + (f"  table hit {hit * 100:.0f}%" if G["table"] else "")
              + f"\n   verify {np.mean([s.verify_ms for s in te]):.1f} ms, draft+other {np.mean([s.other_ms for s in te]):.1f} ms")
        base = [n for n in pick if n[0] in "sabc" and not n.startswith("b'")]
        r = {n: rate(rows, k) for n, k in pick.items()}
        tops = {"old static": max((n for n in base if n != "static own-draft"), key=r.get),
                "new static": max(base, key=r.get)}
        top = tops["new static"]
        rng, blocks = np.random.default_rng(0), np.array_split(np.arange(len(rows)), max(5, len(rows) // 20))
        for n, k in pick.items():
            boot = []
            for _ in range(500):
                ix = np.concatenate([blocks[b] for b in rng.integers(0, len(blocks), len(blocks))])
                sub = [rows[i] for i in ix]
                boot.append(rate(sub, k) / rate(sub, pick[top]) - 1)
            lo, hi = np.percentile(boot, [2.5, 97.5]) * 100
            print(f"   {n:22s}{str(k[1:]):18s} tok/ms {r[n]:.4f}  tokens/req {np.sum([x[k][0] for x in rows]) / sum(s.n for s in te):.2f}"
                  f"  tree {np.sum([x[k][2] for x in rows]) / sum(s.n for s in te):5.1f}  E {np.mean([x[k][3] for x in rows]):5.1f}"
                  f"  vs best baseline {100 * (r[n] / r[top] - 1):+5.1f}% [{lo:+.1f}, {hi:+.1f}]")
        for v, t in tops.items():
            gd, ge = r["d free-ride true-ID"] / r[t] - 1, r.get("e free-ride table-ID", 0) / r[t] - 1
            verdict[v][0].append(bool(gd >= .10))
            verdict[v][1].append(bool(gd > 0 and ge >= gd / 2))
            print(f"   {v}: best baseline = {t:22s} D {gd * 100:+.1f}%  E {ge * 100:+.1f}%")
    for v, (d, e) in verdict.items():
        print(f"\n[{v}]  D {'PASS' if d and all(d) else 'FAIL'} {d}   E {'PASS' if e and all(e) else 'FAIL'} {e}")


if __name__ == "__main__":
    main()
