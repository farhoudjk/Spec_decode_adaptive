"""Offloaded gpt-oss-20b, simulated from measured times. python3 revision/sim_offload.py  (after run_transfer.py, run_fixed.py)

PASS MARK (fixed by the user before any result): (c) >= 1.20x the best of (a) and (b), at 4 AND 16 requests, in 4-bit.
bf16 is reported, not judged. No rescue.
Added by the user before any simulation was run: report it with (1) GPU time only and (2) real wall time, including the
time the CPU needs to issue small passes. PASS needs >= 1.20x in BOTH. If CUDA graphs remove that floor for all three
methods (run_graph.py), GPU time alone decides.

Rules, fixed before the full data was seen:
 - B = expert slots on the GPU per layer (8, 12, 16, 20 of 32). All methods get the same B, plus the same loading buffer.
   (b) has no draft model, so it also gets that model's memory as extra slots (rounded up).
   The mark is judged at one B for both request counts: the B with the best tuning-prompt ratio. All B are printed.
 - A full step must have every expert its tokens need: those not resident are loaded. Loading starts when the layer's
   router is done and overlaps that layer's expert compute: layer time = rest + max(expert compute, loading).
   Loading time = measured pinned copies with a busy GPU. "Perfect overlap" (information only): a whole cycle takes
   max(all compute, all loading).
 - (a) EAGLE3, full step every time, trees of k tokens. The cache keeps the best B experts per layer after each step by
   recency or by decayed use counts, over all tokens or only accepted ones. k and the rule are tuned.
 - (b) one token per request per draft pass, only the M <= B experts ranked best by the last full step, then a full step.
   M and the draft length K are tuned. The text of a greedy draft does not depend on tree size, so it is the text of the
   M-limited runs. No cost is charged for sampling.
 - (c) EAGLE3 steps limited to those M experts, T steps, then the same full step. M, tree size and T are tuned.
 - (b) and (c) may use the B - M other slots for prefetching during the cheap phase: experts most wanted by the cheap
   tokens so far, limited by the slots and by what the link can copy in the time after the first cheap step. Tuned on/off.
 - GPU clock: measured GPU time per pass, kernels back to back. Wall clock: cheap passes take their measured eager time; in a
   full step no layer is faster than the CPU can issue it (smallest measured eager pass / 24 layers). Both use bf16 kernels, tuned. 4-bit experts are
   the checkpoint's own MXFP4 weights, so outputs are the same; no 4-bit kernel for them was measured on this GPU,
   so their compute time is taken as equal to bf16. The effect of this assumption is printed (expert compute x0.5, x1.5).
 - Every batch starts from the same exact state and the same resident experts, for all methods.
Not modelled: experts computed on the CPU, drafts whose resident set changes while drafting, adaptive draft length."""
import collections
import json
import multiprocessing as mp
import os
import pickle

import numpy as np

import replay as R
from replay_tuned import Kernel, loads

out = os.path.abspath("results_revision/offload")
BUDGETS, LIMITS, SCORE, WINDOW = (8, 12, 16, 20), (8, 12, 16, 20), 48, 32
L, NE = 24, 32
DRAFTS = tuple(range(1, 17)) + (18, 20, 22, 24, 28, 32, 40, 47)
KS, KEEP = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32), ("recent", 0.5, 0.8, 0.95)
G = {}


def load_table(fmt):
    t = json.load(open(f"{out}/transfer.json"))
    row = next(r for r in t["rows"] if r["node"] == "node0" and r["format"] == fmt and r["memory"] == "pinned" and r["gpu_busy"])
    return np.interp(np.arange(NE + 1), [0] + [int(k) for k in row["ms"]], [0] + list(row["ms"].values())), t["bytes"][fmt]


class Compute:
    """GPU ms: rest(n, tokens) is a line per request count; expert ms per layer is the kernel model, scaled to these passes"""

    def __init__(self, cells):
        from run_tune import choose
        self.k = Kernel("results_revision/kernel_tune.json")
        self.k.table["tokens"] = {m: q for m, q in choose(json.load(open("results_revision/kernel_tune.json")))[0]["tokens"].items()}
        X, y, self.rest = [], [], {}
        for n in {c["n"] for c in cells}:
            mine = [c for c in cells if c["n"] == n]
            self.rest[n] = np.polyfit([n * c["q"] for c in mine], [c["total"] - c["moe"] for c in mine], 1)
        for c in cells:
            X.append([L, self.raw(c["n"] * c["q"], np.array(c["loads"])).sum()]); y.append(c["moe"])
        X, y = np.array(X), np.array(y)
        self.w = np.linalg.lstsq(X / y[:, None], np.ones(len(y)), rcond=None)[0]
        self.err = {kind: np.mean([abs(self.total(c["n"], c["q"], np.array(c["loads"])) / c["total"] - 1) for c in cells if c["kind"] == kind])
                    for kind in ("one", "verify", "confirm")}

    def raw(self, m, cnt):
        q = self.k.table["tokens"][min(self.k.table["tokens"], key=lambda x: abs(x - m))]
        return self.k.layer_ms(q or ("low" if m <= NE else "high"), m, cnt)

    def moe(self, m, cnt):
        return np.maximum(0, self.w[0] + self.w[1] * self.raw(m, cnt))

    def total(self, n, q, cnt):
        return float(np.polyval(self.rest[n], n * q) + self.moe(n * q, cnt).sum())


def rank(score):
    return np.argsort(np.argsort(-score, 1, kind="stable"), 1)  # 0 = best


def full_step(n, m, cnt, resident, load, scale, wall):
    """(ms with per-layer overlap, pure compute ms, loading ms)"""
    rest, moe = float(np.polyval(G["cm"].rest[n], m)), scale * G["cm"].moe(m, cnt)
    ld = load[((cnt > 0) & ~resident).sum(1)]
    floor = G["floor"][n] / L if wall else 0.0
    return (float(np.maximum(floor, rest / L + np.maximum(moe, ld)).sum()), float(np.maximum(floor, rest / L + moe).sum()), float(ld.sum()))


def cached(b, B, load, scale, wall=False):
    """(a): {setting: (tokens, ms, ms with perfect overlap, loads per step)}"""
    res = {}
    for k in KS:
        for keep in KEEP:
            for only_accepted in (False, True):
                prio = 4 * b["score"].copy()
                resident = rank(prio) < B
                if keep == "recent":
                    prio = b["score"] / (1 + b["score"].max())
                tok = ms = best = ld = 0.0
                for t, (cnt, acc, good) in enumerate(b["trees"][k]):
                    x = full_step(b["n"], b["n"] * k, cnt, resident, load, scale, wall)
                    other = b["other"][8 if k <= 8 else 16 if k <= 16 else 32] if k > 1 else 0.0
                    tok += good; ms += x[0] + other; best += max(x[1] + other, x[2]); ld += x[2]
                    use = acc if only_accepted else cnt
                    prio = np.where(use > 0, t + 1 + use / (1 + use.max()), prio) if keep == "recent" else keep * prio + use
                    may = resident | (cnt > 0)
                    resident = rank(np.where(may, prio, -1.0)) < B
                res[k, keep, only_accepted] = (tok, ms, best, ld / len(b["trees"][k]))
    return res


def cheap_then_full(b, M, N, slots, A, cheap_ms, window_ms, hint, load, one, after, prefetch, scale, wall):
    n, reqs = b["n"], b["runs"][M, N]
    order = rank(b["score_M"][M])
    resident, moved = order < slots, 0
    if prefetch and slots > M:
        want = np.zeros((L, NE))
        for r, h in zip(reqs, hint):
            if h > 0:
                np.add.at(want, (np.arange(L)[None, :, None], r["want"][:h].astype(int)), 1)
        room = int(window_ms / one)
        swaps = []
        for l in range(L):
            spare = sorted(np.nonzero(resident[l] & (order[l] >= M))[0], key=lambda e: (want[l, e], -order[l, e]))
            new = sorted(np.nonzero(~resident[l])[0], key=lambda e: (-want[l, e], order[l, e]))
            swaps += [(want[l, e] - want[l, s], l, e, s) for e, s in zip(new, spare) if want[l, e] > want[l, s]]
        for _, l, e, s in sorted(swaps, reverse=True)[:room]:
            resident[l, e], resident[l, s] = True, False
            moved += 1
    cnt = np.zeros((L, NE), int)
    for r, a in zip(reqs, A):
        np.add.at(cnt, (np.arange(L)[None, :, None], r["experts"][:a + 1].astype(int)), 1)
    x = full_step(n, int((A + 1).sum()), cnt, resident, load, scale, wall)
    good = float((np.minimum([r["run"] for r in reqs], A) + 1).sum())
    return good, cheap_ms + x[0] + after, max(cheap_ms + after + x[1], x[2] + moved * one), x[2]


def methods(job):
    i, fmt, B, scale, wall = job
    b, (load, size) = G["b"][i], G["load"][fmt]
    n, one = b["n"], load[8] / 8
    res = {("a",) + k: v for k, v in cached(b, B, load, scale, wall).items()}
    extra = int(np.ceil(G["draft_bytes"] / size / L))
    for M in (m for m in LIMITS if m <= B):
        part = G["part"]["one", n, 1, M]
        p = part[3] if wall else part[0] + scale * part[1]
        for K in DRAFTS:
            for pre in (False, True):
                res["b", M, K, pre] = cheap_then_full(b, M, 8, B + extra, np.full(n, K), K * p, (K - 1) * p, [K - 1] * n, load, one, 0.0, pre, scale, wall)
        for N in (8, 16):
            part = G["part"]["verify", n, N, M]
            A_, other, after = b["cheap"][M, N]
            v = part[3] if wall else part[0] + scale * part[1]
            for T in range(1, len(A_) + 1):
                A = np.minimum(A_[T - 1], SCORE - 1)
                t = np.cumsum(other[:T] + v)
                h = np.minimum(A_[T - 2], SCORE - 1) if T > 1 else [0] * n
                for pre in (False, True):
                    res["c", M, N, T, pre] = cheap_then_full(b, M, N, B, A, t[-1], t[-1] - t[0], h, load, one, after, pre, scale, wall)
    return job, res


def prepare():
    d = pickle.load(open(f"{out}/raw.data.pkl", "rb"))
    cells = []
    for f in d["fixed"]:
        for c in f.get("cells", ()):
            m = np.median(c["ms"], 0)
            assert np.mean([x[2] for x in c["ms"]]) > .5, "pass not free of CPU waits"
            cells.append(dict(c, n=f["n"], total=m[0], moe=m[1], eager=m[3]))
    G["cells"], G["cm"], G["part"] = cells, Compute(cells), {}
    groups = collections.defaultdict(list)
    for c in cells:
        groups[c["kind"], c["n"], c["q"], c["M"]].append((c["total"] - c["moe"], c["moe"], (np.array(c["loads"]) > 0).sum(1).mean(), c["eager"]))
    G["part"] = {k: np.mean(v, 0) for k, v in groups.items()}
    G["floor"] = {n: min(v[3] for k, v in G["part"].items() if k[1] == n) for n in (4, 16)}
    G["load"] = {f: load_table(f) for f in ("4-bit", "bf16")}
    G["draft_bytes"] = os.path.getsize(os.path.join(os.environ["GPTOSS_DRAFT_PATH"], "model.safetensors"))
    score = {(f["N"], f["key"]): np.array(f["score"]) for f in d["fixed"] if "score" in f}
    steps, B = collections.defaultdict(list), {}
    for s in d["steps"]:
        tag, n, b, _ = s["rids"][0].split("|")
        if len(s["rids"]) == int(n[1:]):  # every request still running
            steps[s["N"], int(tag[1:]), int(n[1:]), b].append(s)
    for (n, name) in sorted({k[2:] for k in steps}):
        b = B[n, name] = {"n": n, "name": name, "split": name.rstrip("0123456789"), "runs": {}, "cheap": {}, "score_M": {}, "other": {}}
        for M in LIMITS:
            for N in (8, 16):
                st = steps[N, M, n, name]
                pos = [[int(r.split("|")[3]) for r in s["rids"]] for s in st]
                acc = np.array([[s["accept_len"][p.index(i)] for i in range(n)] for s, p in zip(st, pos)])
                other = np.array([s["step_ms"] - s["verify_ms"] for s in st])
                after = float(np.mean([s["step_ms"] - s["verify_ms"] - s["draft_ms"] for s in st]))
                b["cheap"][M, N] = (np.cumsum(acc, 0), other, after)
                b.setdefault("live", {})[M, N] = float(np.mean([s["verify_ms"] for s in st]))
                b["other"].setdefault(N, []).append(other.mean())
                path = [[] for _ in range(n)]
                for s in all_steps(d, N, M, n, name):
                    nodes = s["want"].reshape(len(s["rids"]), N, L, 4)
                    for q, r in enumerate(s["rids"]):
                        j = s["accept_index"][q, :s["accept_len"][q]] - q * N
                        path[int(r.split("|")[3])].append(nodes[q, j])
                b["runs"][M, N] = []
                for i in range(n):
                    t = d["texts"][f"N{N}|F{M}|n{n}|{name}|{i}"]
                    o, f = np.array(t["out"][:SCORE]), np.array(t["full"])
                    bad = np.nonzero(o[1:] != f[1:])[0]
                    w = np.concatenate(path[i])
                    assert len(w) >= SCORE - 1, (len(w), name, M)
                    b["runs"][M, N].append({"run": int(bad[0]) if len(bad) else SCORE - 1, "want": w, "experts": t["experts"]})
            b["score_M"][M] = score[8, f"F{M}|n{n}|{name}"]
        b["other"] = {N: float(np.mean(v)) for N, v in b["other"].items()}
        full = steps[32, 0, n, name]
        b["other"][32] = float(np.mean([s["step_ms"] - s["verify_ms"] for s in full]))
        b["score"] = score[32, f"F0|n{n}|{name}"]
        b["trees"] = {k: [] for k in KS}
        for s in full:
            s["queue"] = []
            t = R.Step(s, NE); t.ids = s["experts"].reshape(n, 32, L, 4)
            for k in KS:
                sel = R.static(t, t.score, k)
                b["trees"][k].append((loads(t, sel, NE), loads(t, sel & t.acc, NE), float((sel & t.acc).sum())))
    G["b"] = list(B.values())


def all_steps(d, N, M, n, name):
    pre = f"F{M}|n{n}|{name}|"
    return [s for s in d["steps"] if s["N"] == N and s["rids"][0].startswith(pre)]


def main():
    prepare()
    print("gpt-oss-20b on this A40 pod, experts offloaded to CPU memory. SIMULATED from measured times.")
    print("\n1. Cheap tokens before the first mismatch (of 32), test prompts. GPU experts FIXED since the last full step")
    print("requests    M |  mean  median | none right  all 32 right")
    for n in (16, 4):
        for M in LIMITS:
            r = np.minimum([x["run"] for b in G["b"] if b["n"] == n and b["split"] == "test" for N in (8, 16) for x in b["runs"][M, N]], WINDOW)
            print(f"{n:8d} {M:4d} | {r.mean():5.1f} {np.median(r):7.1f} | {100 * (r == 0).mean():9.0f}% {100 * (r == WINDOW).mean():12.0f}%")
    print("\n2. CPU to GPU, pinned memory, one packed copy per expert, median of 15")
    for r in json.load(open(f"{out}/transfer.json"))["rows"]:
        if r["memory"] == "pinned" and r["node"] == "node0":
            size = json.load(open(f"{out}/transfer.json"))["bytes"][r["format"]]
            print(f"  {r['format']:5s} ({size / 1e6:.1f} MB) GPU {'busy' if r['gpu_busy'] else 'idle'}: " + "  ".join(f"{x} experts {t:.2f} ms" for x, t in r["ms"].items())
                  + f"  = {32 * size / r['ms']['32'] / 1e6:.1f} GB/s")
    print("\nMeasured GPU ms per pass (experts per layer): one token per request / verify trees of 8 and 16 / full step")
    P = G["part"]
    for n in (16, 4):
        print(f"  {n:2d} requests, one token: " + "  ".join(f"M={M or 'all'} {P['one', n, 1, M][:2].sum():.1f}" for M in LIMITS + (0,)) + "   | tree 8: "
              + "  ".join(f"M={M or 'all'} {P['verify', n, 8, M][:2].sum():.1f}" for M in LIMITS + (0,)) + "   | tree 16: "
              + "  ".join(f"M={M or 'all'} {P['verify', n, 16, M][:2].sum():.1f}" for M in LIMITS + (0,)))
        print("     full step confirming " + "  ".join(f"{q - 1}: {v[:2].sum():.1f}" for (kind, n_, q, _), v in sorted(P.items()) if kind == "confirm" and n_ == n))
    print("  compute model error: " + ", ".join(f"{k} {100 * v:.1f}%" for k, v in G["cm"].err.items()))
    print(f"  extra slots per layer for (b), which has no {G['draft_bytes'] / 1e6:.0f} MB draft model: "
          + ", ".join(f"{f} +{int(np.ceil(G['draft_bytes'] / s / L))}" for f, (_, s) in G["load"].items()))

    for n, live in ((16, "0.6092 with trees of 8"), (4, "0.2198 with trees of 16")):  # live values: results_revision/cheap/cheap.txt
        k, x = (8 if n == 16 else 16, "recent", False), [b for b in G["b"] if b["n"] == n and b["split"] == "test"]
        r = [cached(b, NE, G["load"]["4-bit"][0], 1.0)[k] for b in x]
        print(f"  check without offloading, {n} requests: simulated {sum(v[0] for v in r) / sum(v[1] for v in r):.4f} tok/ms, live server {live}")
    jobs = [(i, f, B, s, w) for f, s, w in (("4-bit", 1.0, False), ("bf16", 1.0, False), ("4-bit", 0.5, False), ("4-bit", 1.5, False), ("4-bit", 1.0, True), ("bf16", 1.0, True)) for B in BUDGETS for i in range(len(G["b"]))]
    with mp.get_context("fork").Pool(7) as pool:
        done = dict(pool.imap_unordered(methods, jobs, chunksize=2))
    rate = lambda rows, j: sum(r[0] for r in rows) / sum(r[j] for r in rows)

    def solve(fmt, B, scale, n, j=1, wall=False):
        ids = {s: [i for i, b in enumerate(G["b"]) if b["n"] == n and b["split"] == s] for s in ("tune", "test")}
        keys = set.intersection(*[set(done[i, fmt, B, scale, wall]) for s in ids.values() for i in s])
        r = {}
        for m in "abc":
            get = lambda s, k: [done[i, fmt, B, scale, wall][k] for i in ids[s]]
            k = max(sorted((x for x in keys if x[0] == m), key=str), key=lambda x: rate(get("tune", x), j))
            r[m] = (k, rate(get("tune", k), j), rate(get("test", k), j), np.array(get("test", k)))
        return r

    summary = {}
    for title, fmt, scale, j, wall in (("3. 4-BIT (judged), GPU TIME ONLY: tokens per ms", "4-bit", 1.0, 1, False),
                                 ("4. 4-BIT (judged), REAL WALL TIME with the CPU floor: tokens per ms", "4-bit", 1.0, 1, True),
                                 ("bf16 (not judged), GPU time only", "bf16", 1.0, 1, False), ("bf16 (not judged), real wall time", "bf16", 1.0, 1, True),
                                 ("information: 4-bit with PERFECT overlap of all loading and compute", "4-bit", 1.0, 2, False),
                                 ("information: 4-bit, expert compute twice as fast", "4-bit", 0.5, 1, False),
                                 ("information: 4-bit, expert compute 1.5x slower", "4-bit", 1.5, 1, False)):
        print(f"\n{title}\n  B requests |   (a) every step full     (b) GPU-expert drafts   (c) ours   | (c) / best of (a),(b) test [95%]   on tuning | chosen settings")
        for B in BUDGETS:
            for n in (16, 4):
                r = solve(fmt, B, scale, n, j, wall)
                rng, boot = np.random.default_rng(0), []
                for _ in range(1000):
                    x = rng.integers(0, len(r["a"][3]), len(r["a"][3]))
                    q = {m: r[m][3][x, 0].sum() / r[m][3][x, j].sum() for m in "abc"}
                    boot.append(q["c"] / max(q["a"], q["b"]))
                ratio, tuned = r["c"][2] / max(r["a"][2], r["b"][2]), r["c"][1] / max(r["a"][1], r["b"][1])
                summary[title, B, n] = (ratio, tuned)
                lo, hi = np.percentile(boot, [2.5, 97.5])
                c = r["c"][3]
                print(f"{B:3d} {n:8d} | {r['a'][2]:17.4f} {r['b'][2]:24.4f} {r['c'][2]:16.4f}   | x{ratio:.3f} [{lo:.3f}, {hi:.3f}] {'':8s} x{tuned:.3f}    | "
                      f"a: k={r['a'][0][1]} keep={r['a'][0][2]}{' accepted' if r['a'][0][3] else ''};  b: M={r['b'][0][1]} K={r['b'][0][2]}{' prefetch' if r['b'][0][3] else ''};  "
                      f"c: M={r['c'][0][1]} tree={r['c'][0][2]} T={r['c'][0][3]}{' prefetch' if r['c'][0][4] else ''}, {c[:, 0].mean() / n:.1f} tokens per {c[:, 1].mean():.0f} ms cycle")
        if j == 1 and scale == 1.0:
            print("   loading per full step, ms (a / b / c): " + "  ".join(
                f"B={B} n={n}: " + "/".join(f"{solve(fmt, B, scale, n, 1, wall)[m][3][:, 3].mean():.0f}" for m in "abc") for B in BUDGETS for n in (16, 4)))
    g = json.load(open(f"{out}/graph.json"))
    gone = g["floor_gone_for_all"]
    print("\nCUDA graphs, 4 requests (run_graph.py): " + "; ".join(g["lines"]))
    ok = {}
    for clock, judged in (("GPU time only", "3. 4-BIT (judged), GPU TIME ONLY: tokens per ms"),
                          ("real wall time", "4. 4-BIT (judged), REAL WALL TIME with the CPU floor: tokens per ms")):
        B = max(BUDGETS, key=lambda B: min(summary[judged, B, n][1] for n in (16, 4)))
        got = {n: summary[judged, B, n][0] for n in (16, 4)}
        ok[clock] = min(got.values()) >= 1.2
        print(f"{clock}: {'reached' if ok[clock] else 'NOT reached'} at B={B} (chosen on tuning prompts), 4-bit: 16 requests x{got[16]:.3f}, 4 requests x{got[4]:.3f} (mark 1.20 at both); "
              "B whose test ratio reaches 1.20 at both: " + (str([B for B in BUDGETS if min(summary[judged, B, n][0] for n in (16, 4)) >= 1.2]) or "none"))
    passed = ok["GPU time only"] and (gone or ok["real wall time"])
    print(f"CUDA graphs remove the CPU floor for all three methods: {'yes, GPU time decides' if gone else 'no, both clocks must pass'}")
    print(f"OFFLOADED EXPERTS, FIXED GPU SET + FULL STEP: {'PASS' if passed else 'FAIL'}")


if __name__ == "__main__":
    main()
