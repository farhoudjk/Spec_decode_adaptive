"""Report for run_cheap.py (written before its results). Needs results_revision/cheap/{runs,steps,confirm}.json and
replay.txt = replay_tuned.py on the 16- and 4-request traces (cells rate 3 and rate 2.5)."""
import collections
import json
import re

import numpy as np

WINDOW, SCORE = 32, 48
RATE = {16: "3.0", 4: "2.5"}
NAME = lambda M: f"{M:3d}" if M else "all"


def replay_ratio(path, n):
    part = open(path).read().split(f"== rate {RATE[n]} ")[1].split("== rate")[0]
    val = lambda name: float(re.search(rf"^\s+{re.escape(name)}\s+\(.*?\)\s+\S+\s+(\S+)", part, re.M).group(1))
    return val("a no-experts") / max(val("static"), val("static own-draft")), float(re.search(r"requests/step ([\d.]+)", part).group(1))


def main(out):
    runs, steps, conf = (json.load(open(f"{out}/{f}.json")) for f in ("runs", "steps", "confirm"))
    B = {}  # (n, N, M, split) -> {batch: dict}
    for k, r in runs.items():
        N, tag, n, b, i = k.split("|")
        M = 0 if tag == "full" else int(tag[1:])
        o, f = np.array(r["out"][:SCORE]), np.array(r["full"])
        bad = np.nonzero(o[1:] != f[1:])[0]
        r["run"] = int(bad[0]) if len(bad) else SCORE - 1  # cheap tokens before the first mismatch
        key = (int(n[1:]), int(N[1:]), M, re.sub(r"\d", "", b))
        B.setdefault(key, {}).setdefault(b, {"req": {}, "steps": []})["req"][int(i)] = r
    for s in steps:
        tag, n, b, _ = s["rids"][0].split("|")
        key = (int(n[1:]), s["N"], 0 if tag == "full" else int(tag[1:]), re.sub(r"\d", "", b))
        idx = [int(x.split("|")[3]) for x in s["rids"]]
        B[key][b]["steps"].append((s, dict(zip(idx, s["accept"]))))
    for (n, *_), g in B.items():
        for d in g.values():
            full = [x for x in d["steps"] if len(x[1]) == n]
            d["late"] = next(i for i, x in enumerate(d["steps"]) if len(x[1]) == n)
            d["ms"] = np.array([x[0]["step_ms"] for x in full])
            d["verify"] = np.array([x[0]["verify_ms"] for x in full])
            d["after"] = np.array([x[0]["step_ms"] - x[0]["verify_ms"] - x[0]["draft_ms"] for x in full])
            d["A"] = np.cumsum([[x[1][i] for i in range(n)] for x in full], 0)
            d["run"] = np.array([d["req"][i]["run"] for i in range(n)])
    print("gpt-oss-20b, A40, tuned kernels, real batches. Start states exact, cheap steps limited to M experts per layer.")
    print("batches where some requests began verifying before the others:", sum(d["late"] > 0 for g in B.values() for d in g.values()),
          "of", sum(len(g) for g in B.values()))

    print(f"\n1. Cheap tokens before the first mismatch with the full model (at most {WINDOW}); test prompts")
    print("requests tree    M |  mean  median | none right  all 32 right | per-token mismatch rate before the first one")
    for (n, N, M, split), g in sorted(B.items(), key=lambda x: (-x[0][0], x[0][1], x[0][2] or 99)):
        if split == "test":
            r = np.minimum(np.concatenate([d["run"] for d in g.values()]), WINDOW)
            print(f"{n:8d} {N:4d}  {NAME(M)} | {r.mean():5.1f} {np.median(r):7.1f} | {100 * (r == 0).mean():9.0f}% {100 * (r == WINDOW).mean():12.0f}% |"
                  f" {100 * (r < WINDOW).sum() / (r + (r < WINDOW)).sum():5.1f}%")
    r = [x for x in runs.values() if "fixed" in x]
    gaps = [runs[k]["gap"][runs[k]["run"] + 1] for k in runs if "|full|" in k and runs[k]["run"] < WINDOW - 1]
    print(f"control (all experts): {len(gaps)} texts differ at some token; log-prob gap there: median {np.median(gaps) if gaps else 0:.3f}, "
          f"90% below {np.percentile(gaps, 90) if gaps else 0:.3f}")

    print("\n2. Measured passes on the same real batches: mean over batches of the median of 5 runs")
    ms, Lc = {}, (8, 16, 24, 32)
    for n in sorted({c["n"] for c in conf}, reverse=True):
        for N in sorted({c["tree"] for c in conf}):
            c = [x for x in conf if x["n"] == n and x["tree"] == N]
            f = lambda k: float(np.mean([np.median(x["ms"][k]) for x in c]))
            e = lambda k: float(np.mean([x["experts"][k] for x in c]))
            print(f"  {n:2d} requests, tree {N:2d}, {len(c)} batches: " + "  ".join(f"M={NAME(M).strip()} {f(f'verify{M}'):.1f} ms (E {e(f'verify{M}'):.1f})" for M in (8, 12, 16, 0)))
        c = [x for x in conf if x["n"] == n]
        ms[n] = [float(np.mean([np.median(x["ms"][f"confirm{L}"]) for x in c])) for L in Lc]
        print(f"  {n:2d} requests, full step confirming " + "  ".join(f"{L}: {t:.1f} ms" for L, t in zip(Lc, ms[n]))
              + f"   (reproduces the full model's text at {100 * np.mean([v for x in c for v in x['agree'].values()]):.1f}% of tokens)")
    print("  live steps, first 8 of each run: verify ms / whole step ms (draft + verify + draft update)")
    for n, N in sorted({k[:2] for k in B}, reverse=True):
        print(f"  {n:2d} requests, tree {N:2d}: " + "  ".join("M={} {:.1f}/{:.1f}".format(NAME(M).strip(), *(np.mean([d[x][:8].mean() for d in B[n, N, M, 'test'].values()]) for x in ("verify", "ms"))) for M in (8, 12, 16, 0)))

    print("\n3. After the first mismatch, with that token fixed: cheap tokens after it that equal the full model's new text")
    print("requests    M | texts  positions left | equal until the next difference  equal in total")
    G = collections.defaultdict(list)
    for k, x in runs.items():
        if "fixed" in x and "|test" in k:
            j = x["run"] + 1
            a, b = np.array(x["out"][j + 1:WINDOW + 1]), np.array(x["fixed"])
            m = min(len(a), len(b))
            if m:
                same = a[:m] == b[:m]
                G[int(k.split("|")[2][1:]), int((re.search(r"\|M(\d+)", k) or [0, 0])[1])].append((m, m if same.all() else int(np.argmin(same)), int(same.sum())))
    for (n, M), v in sorted(G.items(), key=lambda x: (-x[0][0], x[0][1] or 99)):
        v = np.array(v, float)
        print(f"{n:8d}  {NAME(M)} | {len(v):5d} {v[:, 0].mean():15.1f} | {v[:, 1].mean():31.1f} {v[:, 2].mean():15.1f} ({100 * v[:, 2].sum() / v[:, 0].sum():.0f}%)")

    print("\n4. Tokens per ms. M, tree and T (cheap steps per full step) chosen on tuning prompts")
    verdict = {}
    for n in (16, 4):
        slope = np.polyfit(Lc, ms[n], 1)
        t_full = lambda A: float(np.interp(A, Lc, ms[n]) if A >= Lc[0] else ms[n][0] + (A - Lc[0]) * slope[0])

        def cheap(d, T):
            A = np.minimum(d["A"][T - 1], SCORE - 1)
            return float((np.minimum(d["run"], A) + 1).sum()), float(d["ms"][:T].sum() + t_full(A.mean()) + d["after"][:T].mean()), float(A.mean())

        def static(d):
            return float(d["A"][7].sum()), float(d["ms"][:8].sum()), 0

        def table(split):
            t = {("static", N): [static(d) for d in B[n, N, 0, split].values()] for N in sorted({k[1] for k in B})}
            for (n_, N, M, s), g in B.items():
                if n_ == n and M and s == split:
                    for T in range(1, 1 + min(len(d["ms"]) for d in g.values())):
                        t[M, N, T] = [cheap(d, T) for d in g.values()]
            return {k: np.array(v) for k, v in t.items()}

        rate = lambda v: v[:, 0].sum() / v[:, 1].sum()
        tu, te = table("tune"), table("test")
        ok = [k for k in tu if k[0] != "static" and k in te and tu[k][:, 2].mean() <= WINDOW]
        ref = max((k for k in tu if k[0] == "static"), key=lambda k: rate(tu[k]))
        ratio, traced = replay_ratio(f"{out}/replay.txt", n)
        base = rate(te[ref]) * ratio
        print(f"\n {n} requests: best fixed tree with all experts N={ref[1]}: {rate(te[ref]):.4f} tok/ms; no-experts / best fixed tree in the replay "
              f"({traced:.1f} requests/step) x{ratio:.3f}  ->  no-experts baseline {base:.4f} tok/ms")
        print("     M tree  T | tokens to confirm  output/request  cycle ms   tok/ms | vs no-experts [95%]      vs same fixed tree run")
        best = max(ok, key=lambda k: rate(tu[k]))
        for M in (8, 12, 16):
            k = max((x for x in ok if x[0] == M), key=lambda x: rate(tu[x]))
            v, w, rng = te[k], te[ref], np.random.default_rng(0)
            boot = []
            for _ in range(2000):  # the same batches are used by both methods, so they are resampled together
                j = rng.integers(0, len(v), len(v))
                boot.append(rate(v[j]) / (rate(w[j]) * ratio))
            lo, hi = np.percentile(boot, [2.5, 97.5])
            print(f"   {M:3d} {k[1]:4d} {k[2]:2d} | {v[:, 2].mean():17.1f} {v[:, 0].mean() / n:15.1f} {v[:, 1].mean():9.1f} {rate(v):8.4f} |"
                  f" x{rate(v) / base:.3f} [{lo:.3f}, {hi:.3f}]   x{rate(v) / rate(w):.3f}{'   <- chosen on tuning prompts' if k == best else ''}")
        top = max(ok, key=lambda k: rate(te[k]))
        verdict[n] = rate(te[best]) / base
        ideal = {}  # added after the results, for information: same measured times, every cheap token counted as right
        for M in (8, 12, 16):
            for k in (x for x in ok if x[0] == M):
                v = te[k]
                ideal[M] = max(ideal.get(M, 0), (v[:, 2] * n + n).sum() / v[:, 1].sum() / base)
        print("   for information (added after the results): if no cheap token were ever wrong: " + "  ".join(f"M={M} x{x:.2f}" for M, x in ideal.items()))
        print(f"   for information: best setting picked on the test prompts themselves {top}: x{rate(te[top]) / base:.3f}; if cheap steps also gained the "
              f"no-experts tree ratio: x{rate(te[best]) / rate(te[ref]):.3f}")
    print(f"\nFEW-EXPERT CHEAP STEPS: {'PASS' if verdict[16] >= 1.2 else 'FAIL'}  16 requests x{verdict[16]:.3f} (mark 1.20); 4 requests x{verdict[4]:.3f} (not judged)")
