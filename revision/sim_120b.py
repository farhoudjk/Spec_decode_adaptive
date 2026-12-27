"""Step 2: gpt-oss-120b with offloaded experts, simulated from measured times. python3 revision/sim_120b.py  (after run_120b.py 8, 16, 32)
Pass mark and data rules: run_120b.py. The rules below were written before any 120b data existed.

 - Same model of a cycle as sim_offload.py: a full step needs every expert its tokens use; a missing one is loaded, and
   loading overlaps that layer's expert compute. Layer time = rest + max(expert compute, loading). (a) keeps an expert cache
   (rule and tree size tuned); (b) and (c) keep M <= S fixed experts while drafting and may prefetch into the other slots
   (tuned on/off). (b) has no draft model and gets its memory as extra slots. All settings are chosen per cell on tuning prompts.
 - (d) = the better of (a) and (b) when missing experts run on the CPU instead of being loaded. Layer time = rest +
   max(GPU compute of the resident experts, CPU compute + moving the activations there and back). In favour of (d): new
   experts for its cache are loaded in the background, and only cost time when that takes longer than the step ((a) part) or
   nothing at all ((b) part).
 - CPU time: this pod's CPU, llama.cpp's MXFP4 kernels (cpu_expert/bench.cpp), best thread and layout setting.
   ms = c0 + c1 experts + c2 token-expert pairs, fitted to the measured grid.
 - GPU expert compute: ms per layer = c0 + c1 experts used + c2 token-expert pairs, fitted to the measured passes, error printed.
 - Clocks: (1) real wall time: cheap passes take their measured eager wall time, and in a full step no layer is faster than
   the CPU can issue it. (2) GPU time, which is what a server with CUDA graphs gets. The user's earlier rule is kept:
   a cell passes only if (c) reaches 1.20x in BOTH, so an eager-mode CPU floor cannot decide the result.
Measurement notes, from before any simulation was run: the check "pass free of CPU waits" first failed for trees of 8. The check
was at fault (a 36-layer pass overfills the GPU's command queue by itself). It now tests directly that the GPU was never idle:
108 of 108 passes are clean and the times stayed within about 1%. The timed passes no longer load experts either. The tree 8 times
come from that repeat (retime_*).
Reported, not judged: 64 and 84 slots; (c) with its missing experts on the CPU."""
import collections
import glob
import json
import multiprocessing as mp
import os
import pickle

import numpy as np

import replay as R
import sim_offload as O
from replay_tuned import loads

big = os.path.abspath("results_revision/big")
SLOTS, JUDGED = (32, 48, 64, 84), (32, 48)
O.L, O.NE, O.LIMITS, O.BUDGETS = L, NE, _, _ = 36, 128, SLOTS, SLOTS
G, SCORE = O.G, O.SCORE


def linear(rows, y):
    X, y = np.array(rows, float), np.array(y, float)
    w = np.linalg.lstsq(X / y[:, None], np.ones(len(y)), rcond=None)[0]
    return w, float(np.mean(np.abs(X @ w / y - 1)))


class Compute:
    def __init__(self, cells):
        self.rest = {n: np.polyfit([n * c["q"] for c in cells if c["n"] == n], [c["total"] - c["moe"] for c in cells if c["n"] == n], 1)
                     for n in {c["n"] for c in cells}}
        self.w, self.err = linear([[L, (np.array(c["loads"]) > 0).sum(), np.sum(c["loads"])] for c in cells], [c["moe"] for c in cells])

    def moe(self, m, cnt):
        x = (cnt > 0).sum(1)
        return np.where(x > 0, np.maximum(0, self.w[0] + self.w[1] * x + self.w[2] * cnt.sum(1)), 0.0)


def full_step(n, m, cnt, resident, load, scale, wall):
    miss = (cnt > 0) & ~resident
    rest = float(np.polyval(G["cm"].rest[n], m)) / L
    floor = G["floor"][n] / L if wall else 0.0
    if G["on_cpu"]:
        x, pairs = miss.sum(1), (cnt * miss).sum(1)
        w, c = G["cpu"], G["copy"]
        other = np.where(x > 0, np.maximum(0, w[0] + w[1] * x + w[2] * pairs) + c[0] + c[1] * np.minimum(pairs, m), 0.0)
        moe = G["cm"].moe(m, cnt * resident)
    else:
        other, moe = load[miss.sum(1)], G["cm"].moe(m, cnt)
    return (float(np.maximum(floor, rest + np.maximum(moe, other)).sum()), float(np.maximum(floor, rest + moe).sum()), float(other.sum()))


O.full_step = full_step


def cached_cpu(b, B, load, wall):
    """(a) with missing experts on the CPU. The cache changes in the background, or never ("static")"""
    res = {}
    for k in O.KS:
        for keep in ("static",) + O.KEEP:
            prio, resident = 4 * b["score"].copy(), O.rank(b["score"]) < B
            if keep == "recent":
                prio = b["score"] / (1 + b["score"].max())
            tok = ms = other_ms = 0.0
            for t, (cnt, _, good) in enumerate(b["trees"][k]):
                x = full_step(b["n"], b["n"] * k, cnt, resident, load, 1.0, wall)
                step, new = x[0] + (b["other"][8 if k <= 8 else 16 if k <= 16 else 32] if k > 1 else 0.0), resident
                if keep != "static":
                    prio = np.where(cnt > 0, t + 1 + cnt / (1 + cnt.max()), prio) if keep == "recent" else keep * prio + cnt
                    new = O.rank(prio) < B
                    step = max(step, load[1] * (new & ~resident).sum())
                resident = new
                tok += good; ms += step; other_ms += x[2]
            res[k, keep] = (tok, ms, ms, other_ms / len(b["trees"][k]))
    return res


def methods(job):
    i, S, wall = job
    G["on_cpu"] = False
    _, res = O.methods((i, "4-bit", S, 1.0, wall))
    G["on_cpu"] = True
    _, cpu = O.methods((i, "4-bit", S, 1.0, wall))
    for k, v in cached_cpu(G["b"][i], S, G["load"]["4-bit"][0], wall).items():
        res[("da",) + k] = v
    for k, v in cpu.items():
        if k[0] in "bc":
            res[("d" + k[0],) + k[1:]] = v
    return job, res


def steps(N):
    for p in glob.glob(f"{big}/raw.steps_N{N}.*"):
        with open(p, "rb") as f:
            while True:
                try:
                    r = pickle.load(f)
                except EOFError:
                    break
                if "want" in r and r["rids"][0].startswith("F"):
                    yield r


def prepare():
    cells, score, texts, seen = [], {}, {}, collections.defaultdict(list)
    for N in (8, 16, 32):
        for r in map(json.loads, open(f"{big}/raw.native_N{N}")):
            if "score" in r:
                score[N, r["key"]] = np.array(r["score"])
            for c in r.get("cells", ()) if N != 8 else ():
                m = np.median(c["ms"], 0)
                assert m[2] > .5, "pass not free of CPU waits"
                cells.append(dict(c, n=r["n"], total=m[0], moe=m[1], eager=m[3]))
        for r in map(json.loads, open(f"{big}/raw.retime_native_N8")) if N == 8 else ():
            for c in r.get("cells", ()):
                m = np.median(c["ms"], 0)
                assert m[2] > .5, "pass not free of CPU waits"
                cells.append(dict(c, n=r["n"], total=m[0], moe=m[1], eager=m[3]))
        for r in map(json.loads, open(f"{big}/raw.texts_N{N}.jsonl")):
            texts[N, r["rid"]] = {"out": r["out"]}
        for s in steps(N):
            tag, n, b, _ = s["rids"][0].split("|")
            seen[N, int(tag[1:]), int(n[1:]), b].append(s)
        if N < 32:
            with open(f"{big}/raw.native_N{N}.scores", "rb") as f:
                while True:
                    try:
                        for rid, (top, ids) in pickle.load(f).items():
                            texts[N, rid.split("|")[1].replace("/", "|")].update(full=top[:SCORE], experts=ids[1:])
                    except EOFError:
                        break
    G["cells"], G["cm"] = cells, Compute(cells)
    groups = collections.defaultdict(list)
    for c in cells:
        groups[c["kind"], c["n"], c["q"], c["M"]].append((c["total"] - c["moe"], c["moe"], (np.array(c["loads"]) > 0).sum(1).mean(), c["eager"]))
    G["part"] = {k: np.mean(v, 0) for k, v in groups.items()}
    G["floor"] = {n: min(v[3] for k, v in G["part"].items() if k[1] == n) for n in (4, 16)}
    table, size = O.load_table("4-bit")
    G["load"] = {"4-bit": (np.concatenate([table[:33], table[32] * np.arange(33, NE + 1) / 32]), size)}
    import run_120b
    from huggingface_hub import snapshot_download
    path = snapshot_download(run_120b.DRAFT, local_files_only=True)
    G["draft_bytes"] = sum(os.path.getsize(p) for p in glob.glob(path + "/*.safetensors"))
    cpu = json.load(open("results_revision/native/cpu_experts.json"))
    best = min(cpu["runs"], key=lambda r: sum(c["ms"] for c in r["cells"]))
    G["cpu"], G["cpu_err"] = linear([[1, c["x"], c["x"] * c["t"]] for c in best["cells"]], [c["ms"] for c in best["cells"]])
    G["cpu_set"], G["copy"] = f"{best['threads']} threads{', repacked' if best['repack'] else ''}", cpu["copy_ms"]
    G["b"] = []
    for n, name in sorted({k[2:] for k in seen}):
        b = {"n": n, "name": name, "split": name.rstrip("0123456789"), "runs": {}, "cheap": {}, "score_M": {}, "other": {}}
        other_ms = collections.defaultdict(list)
        for M in SLOTS:
            for N in (8, 16):
                every = seen[N, M, n, name]
                st = [s for s in every if len(s["rids"]) == n]
                pos = [[int(r.split("|")[3]) for r in s["rids"]] for s in st]
                acc = np.array([[s["accept_len"][p.index(i)] for i in range(n)] for s, p in zip(st, pos)])
                other = np.array([s["step_ms"] - s["verify_ms"] for s in st])
                b["cheap"][M, N] = (np.cumsum(acc, 0), other, float(np.mean([s["step_ms"] - s["verify_ms"] - s["draft_ms"] for s in st])))
                other_ms[N].append(other.mean())
                path = [[] for _ in range(n)]
                for s in every:
                    nodes = s["want"].reshape(len(s["rids"]), N, L, 4)
                    for q, r in enumerate(s["rids"]):
                        path[int(r.split("|")[3])].append(nodes[q, s["accept_index"][q, :s["accept_len"][q]] - q * N])
                b["runs"][M, N] = []
                for i in range(n):
                    t = texts[N, f"F{M}|n{n}|{name}|{i}"]
                    bad = np.nonzero(np.array(t["out"][1:SCORE]) != np.array(t["full"][1:]))[0]
                    w = np.concatenate(path[i])
                    assert len(w) >= SCORE - 1, (len(w), name, M)
                    b["runs"][M, N].append({"run": int(bad[0]) if len(bad) else SCORE - 1, "want": w, "experts": t["experts"]})
            b["score_M"][M] = score[8, f"F{M}|n{n}|{name}"]
        full = [s for s in seen[32, 0, n, name] if len(s["rids"]) == n]
        b["other"] = {**{N: float(np.mean(v)) for N, v in other_ms.items()}, 32: float(np.mean([s["step_ms"] - s["verify_ms"] for s in full]))}
        b["score"], b["trees"] = score[32, f"F0|n{n}|{name}"], {k: [] for k in O.KS}
        for s in full:
            s["queue"], s["experts"] = [], s["want"]
            t = R.Step(s, NE); t.ids = s["want"].reshape(n, 32, L, 4)
            for k in O.KS:
                sel = R.static(t, t.score, k)
                b["trees"][k].append((loads(t, sel, NE), loads(t, sel & t.acc, NE), float((sel & t.acc).sum())))
        G["b"].append(b)


def main():
    prepare()
    P = G["part"]
    print(f"gpt-oss-120b, native 4-bit, offloaded experts, SIMULATED from times measured on: {os.environ.get('GPU_NAME', 'A40 pod (PRELIMINARY: the judged run needs the 80 GB GPU)')}")
    print("\n1. Cheap tokens before the first mismatch (of 32), test prompts. GPU experts FIXED since the last full step\nrequests slots |  mean  median | none right  all 32 right")
    for n in (16, 4):
        for M in SLOTS:
            r = np.minimum([x["run"] for b in G["b"] if b["n"] == n and b["split"] == "test" for N in (8, 16) for x in b["runs"][M, N]], 32)
            print(f"{n:8d} {M:5d} | {r.mean():5.1f} {np.median(r):7.1f} | {100 * (r == 0).mean():9.0f}% {100 * (r == 32).mean():12.0f}%")
    print("\n2. Measured ms per pass, GPU (eager wall)")
    for n in (16, 4):
        for title, kind, q in (("one token", "one", 1), ("tree of 8", "verify", 8), ("tree of 16", "verify", 16)):
            print(f"  {n:2d} requests, {title:10s}: " + "  ".join(f"M={M or 'all'} {P[kind, n, q, M][:2].sum():.0f} ({P[kind, n, q, M][3]:.0f})" for M in SLOTS + (0,)))
        print("     full step confirming " + "  ".join(f"{q - 1}: {v[:2].sum():.0f}" for (kind, n_, q, _), v in sorted(P.items()) if kind == "confirm" and n_ == n))
    print(f"  GPU expert model error {100 * G['cm'].err:.1f}%. CPU ({G['cpu_set']}): {G['cpu'][0]:.2f} + {G['cpu'][1]:.3f} x experts + {G['cpu'][2]:.4f} x token-expert pairs ms per layer, error {100 * G['cpu_err']:.0f}%."
          f" Loading one expert {G['load']['4-bit'][0][1]:.2f} ms. Extra slots for (b): {int(np.ceil(G['draft_bytes'] / G['load']['4-bit'][1] / L))}")
    jobs = [(i, S, w) for w in (True, False) for S in SLOTS for i in range(len(G["b"]))]
    with mp.get_context("fork").Pool(7) as pool:
        done = dict(pool.imap_unordered(methods, jobs, chunksize=1))
    rate = lambda rows: sum(r[0] for r in rows) / sum(r[1] for r in rows)
    names, ok = ("a", "b", "da", "db", "c", "dc"), {}
    for wall in (True, False):
        print(f"\n{'3. REAL WALL TIME' if wall else '4. GPU TIME (server with CUDA graphs)'}, tokens per second, test prompts\n"
              "slots requests |     (a)     (b)   (d):a   (d):b |     (c) | (c) / best of a,b,d [95%]   on tuning | (c) with CPU, not judged | settings")
        for S in SLOTS:
            for n in (16, 4):
                ids = {s: [i for i, b in enumerate(G["b"]) if b["n"] == n and b["split"] == s] for s in ("tune", "test")}
                keys = set.intersection(*[set(done[i, S, wall]) for s in ids.values() for i in s])
                r = {}
                for m in names:
                    get = lambda s, k: [done[i, S, wall][k] for i in ids[s]]
                    k = max(sorted((x for x in keys if x[0] == m), key=str), key=lambda x: rate(get("tune", x)))
                    r[m] = (k, rate(get("tune", k)), rate(get("test", k)), np.array(get("test", k)))
                rivals, rng, boot = names[:4], np.random.default_rng(0), []
                for _ in range(1000):
                    x = rng.integers(0, len(ids["test"]), len(ids["test"]))
                    q = {m: r[m][3][x, 0].sum() / r[m][3][x, 1].sum() for m in names}
                    boot.append(q["c"] / max(q[m] for m in rivals))
                ratio, tuned = (r["c"][j] / max(r[m][j] for m in rivals) for j in (2, 1))
                ok[wall, S, n] = ratio
                lo, hi = np.percentile(boot, [2.5, 97.5])
                print(f"{S:5d} {n:8d} | " + " ".join(f"{1000 * r[m][2]:7.1f}" for m in rivals) + f" | {1000 * r['c'][2]:7.1f} | x{ratio:.3f} [{lo:.3f}, {hi:.3f}]        x{tuned:.3f}    | {1000 * r['dc'][2]:10.1f} x{r['dc'][2] / max(r[m][2] for m in rivals):.3f}        | "
                      + "; ".join(f"{m}: {','.join(map(str, r[m][0][1:]))}" for m in names))
    cells = {(S, n): min(ok[True, S, n], ok[False, S, n]) for S in JUDGED for n in (16, 4)}
    print("\nJudged cells, the lower of the two clocks (mark 1.20 in all four): " + ", ".join(f"{S} slots {n} requests x{v:.3f}" for (S, n), v in cells.items()))
    print(f"GPT-OSS-120B OFFLOADED, FIXED GPU SET + FULL STEP: {'PASS' if min(cells.values()) >= 1.2 else 'FAIL'}")


if __name__ == "__main__":
    main()
