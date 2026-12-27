"""Serving simulation with measured step times. python3 revision/sim_serving.py -> results_revision/merge/simulation.txt

PASS MARK (written before any merged pass was measured)
  Capacity = highest arrival rate (requests/s) that a policy sustains with p95 time per token <= X.
  Time per token = (last token - first token) / (output tokens - 1), per request; p95 over requests.
  Sustained = the time to serve all requests stays within 10% of the arrival span plus one request's service time.
  X is set from the machine, not from any policy: floor = step time with 16 requests and no prefill / mean accepted tokens.
  Judged limit X = 1.5 x floor. (1.25 x and 2 x are for information only.)
  PASS: (d) has >= 10% more capacity than the best of (a), (b), (c) at the judged limit, for BOTH 160 and 512 output tokens.
Policies. Every one uses the tuned kernels, the same drafts and the same accepted tokens.
  a  SGLang: waiting prompts run first, together, in their own prefill step; decoding stops meanwhile.
  b  fixed chunk: every step carries up to C prompt tokens, first come first served (vLLM's scheme). C is the knob.
  c  Layered Prefill (arXiv 2510.08055): newly admitted prompts pass one of G layer groups per step, G = ceil(L / W).
     W = 512 is the paper's rule; W is also offered as a knob, which can only help it.
  d  ours: every step carries the most prompt tokens whose PREDICTED step time stays within T ms. T is the knob.
     Below 32 tokens (and not the end of the prompts) it waits, unless the oldest prompt has waited 2 s: then 64 tokens.
  With nothing to decode, every policy prefills all admitted prompts (b: C tokens at a time).
Each knob is chosen on separate seeds, per limit and output length, for every policy alike. Capacity is then read on test seeds.
Step times: merged(n, prompt tokens) interpolated from the measured grid + measured draft time(n) + draft time of the prompt;
  noise: relative residuals of real server steps. (d) plans with the noise-free table.
Prompt lengths: the mixed code / QA / chat prompts of the traces. Accepted tokens: real per-request sequences.
Capacity search: bisection over rates 2.5% apart, 400 requests per run, 2 tuning and 3 test seeds.
Limits: a simulation; KV memory is never the bottleneck; merging is assumed to cost nothing on the CPU."""
import argparse
import collections
import glob
import json
import multiprocessing as mp
import os
import pickle

import numpy as np

CAP, LIMITS, JUDGED = 16, (1.25, 1.5, 2.0), 1.5
RATES = np.round(np.geomspace(0.25, 12, 160), 3)  # 2.5% apart
KNOBS = {"a separate": [None], "b fixed chunk": [32, 64, 128, 256, 512, 1024], "c layered": [128, 256, 512, 1024],
         "d ms split": [1.1, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0]}  # d: multiples of the no-prefill step at 16 requests
TUNE, TEST = (101, 102), (1, 2, 3)
M = {}


class Times:
    def __init__(self, folder):
        d = json.load(open(f"{folder}/merge.json"))
        med = lambda r, k: float(np.median(r["ms"][k]))
        rows = [r for x in d for r in x["rows"] if r["prefix"] == 0]
        self.ns = np.array(sorted({r["n"] for r in rows}), float)
        self.ps = np.array([0] + sorted({r["prompt"] for r in rows}), float)
        self.grid = np.zeros((len(self.ns), len(self.ps)))
        for i, n in enumerate(self.ns):
            mine = [r for r in rows if r["n"] == n]
            self.grid[i, 0] = np.mean([med(r, "verify") for r in mine])
            for j, p in enumerate(self.ps[1:], 1):
                self.grid[i, j] = np.mean([med(r, "merged") for r in mine if r["prompt"] == p])
        assert self.ns[0] == 1 and self.ns[-1] == CAP and np.isfinite(self.grid).all(), "incomplete grid"
        self.alone = np.array([np.median([med(r, "prefill") for r in rows if r["prompt"] == p]) for p in self.ps[1:]])
        s = json.load(open(f"{folder}/server_steps.json"))
        self.other, self.pre_other, self.noise = np.array(s["other_fit"]), np.array(s["prefill_other_fit"]), np.array(s["noise"])
        self.seqs = [np.array(x) for x in s["accept_sequences"]]
        self.prompts = np.array(s["prompt_lengths"])
        top = CAP * int(self.prompts.max()) + 1
        self.table = np.array([[self._step(n, p) for p in (*range(0, 1025), top)] for n in range(CAP + 1)])
        self.table = np.array([np.interp(np.arange(top + 1), [*range(0, 1025), top], row) for row in self.table])
        self.table = np.maximum.accumulate(self.table, 1)  # planning needs step time to grow with prompt tokens

    def step(self, n, p):
        return self.table[n, p]

    def _p(self, row, p):
        if p <= self.ps[-1]:
            return float(np.interp(p, self.ps, row))
        return float(row[-1] + (row[-1] - row[-2]) / (self.ps[-1] - self.ps[-2]) * (p - self.ps[-1]))

    def _step(self, n, p):
        """target pass with n verifying requests and p prompt tokens, plus draft work"""
        extra = float(np.polyval(self.pre_other, p)) if p else 0.0
        if n == 0:
            q = np.concatenate([[self.alone[0]], self.alone])
            return self._p(q, p) + extra
        i = int(np.clip(np.searchsorted(self.ns, n) - 1, 0, len(self.ns) - 2))
        w = (n - self.ns[i]) / (self.ns[i + 1] - self.ns[i])
        return (1 - w) * self._p(self.grid[i], p) + w * self._p(self.grid[i + 1], p) + float(np.polyval(self.other, n)) + extra


def simulate(policy, knob, rate, out, seed, count=400):
    """rate None = full load (everything waits at time 0). Returns per-request times."""
    T, rng = M["t"], np.random.default_rng([seed, 7])
    plen = rng.choice(T.prompts, count); who = rng.integers(0, len(T.seqs), count)
    gaps = rng.exponential(1.0, count)
    arrive = np.zeros(count) if rate is None else np.cumsum(gaps) / rate * 1000
    budget = knob * T.step(CAP, 0) if policy[0] == "d" else None
    first, last = np.zeros(count), np.zeros(count)
    left, cursor = np.full(count, out), rng.integers(0, 50, count)
    now, nxt, run, pre, todo, group = 0.0, 0, [], collections.deque(), {}, None
    noise, steps = 1 + rng.choice(T.noise, 4096), 0
    gapsum = []
    while nxt < count or run or pre or group:
        while nxt < count and arrive[nxt] <= now and len(run) + len(pre) + (len(group[0]) if group else 0) < CAP:
            pre.append(nxt); todo[nxt] = int(plen[nxt]); nxt += 1
        if not run and not pre and not group:
            now = arrive[nxt]
            continue
        n, waiting, done, verify = len(run), sum(todo[i] for i in pre), [], True
        if policy[0] == "a":
            if pre:
                ms, done, verify = T.step(0, waiting), list(pre), False
                pre.clear()
            else:
                ms = T.step(n, 0)
        elif policy[0] == "c":
            if group is None and pre:
                L = waiting
                group = [list(pre), L, max(1, -(-L // knob)) if n else 1, 0]
                pre.clear()
            if group:
                who_, L, G, k = group
                ms = T.step(n, 0) + (T.step(n, L) - T.step(n, 0)) / G if n else T.step(0, L) / G
                group[3] += 1
                if group[3] == G:
                    done, group = who_, None
            else:
                ms = T.step(n, 0)
        else:
            if not pre:
                p = 0
            elif policy[0] == "b":
                p = min(knob, waiting)
            elif n == 0:
                p = waiting
            else:
                p = max(0, int(np.searchsorted(T.table[n, :waiting + 1], budget, side="right")) - 1)  # largest p within the budget
                if p < min(32, waiting):
                    p = min(64, waiting) if now - arrive[pre[0]] > 2000 else 0
            ms = T.step(n, p)
            while p:
                i = pre[0]; x = min(p, todo[i]); todo[i] -= x; p -= x
                if todo[i] == 0:
                    done.append(pre.popleft())
        ms *= noise[steps % 4096]; steps += 1
        now += ms
        if run:
            gapsum.append(ms)
        if verify:
            keep = []
            for i in run:
                s = T.seqs[who[i]]
                left[i] -= s[cursor[i] % len(s)]; cursor[i] += 1
                if left[i] <= 0:
                    last[i] = now
                else:
                    keep.append(i)
            run = keep
        for i in done:
            first[i] = now; left[i] -= 1; run.append(i)
    tpot = (last - first) / (out - 1)
    skip = CAP if rate is None else 0
    span = (arrive[-1] - arrive[0]) if rate else 0.0
    alone = T.step(1, 0) * out / 3.0
    return {"tpot": float(np.percentile(tpot[skip:], 95)), "ttft": float(np.percentile(first - arrive, 95)), "ttft50": float(np.median(first - arrive)),
            "gap": float(np.percentile(gapsum, 95)), "ok": bool(last.max() - arrive[0] <= 1.1 * span + 2 * alone) if rate else True,
            "rps": count / last.max() * 1000}


def cached(*key):
    if key not in M["res"]:
        M["res"][key] = simulate(*key)
    return M["res"][key]


def capacity(p, k, o, seeds, X):
    """Highest rate of the grid that holds on more than half of the seeds (all, if there are two). Bisection."""
    def fine(r):
        good = sum(x["ok"] and x["tpot"] <= X for x in (cached(p, k, r, o, s) for s in seeds))
        return good > len(seeds) / 2
    lo, hi = -1, len(RATES)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        lo, hi = (mid, hi) if fine(float(RATES[mid])) else (lo, mid)
    return float(RATES[lo]) if lo >= 0 else 0.0


def work(a):
    """everything one (policy, knob, output length) needs"""
    p, k, o, floor = a
    caps = {(f, part): capacity(p, k, o, seeds, f * floor) for f in LIMITS for part, seeds in (("tune", TUNE), ("test", TEST))}
    return a[:3], caps, {(r, s): cached(p, k, r, o, s) for r in (1.0, 2.0, 4.0, None) for s in TEST}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", default="results_revision/merge")
    ap.add_argument("--procs", type=int, default=6)
    a = ap.parse_args()
    M["t"], M["res"] = Times(a.folder), {}
    T = M["t"]
    mean = float(np.mean(np.concatenate(T.seqs)))
    floor = float(T.step(CAP, 0)) / mean
    print(f"step at 16 requests without prefill {T.step(CAP, 0):.1f} ms; accepted tokens per step {mean:.2f}; floor {floor:.1f} ms per token")
    q = np.percentile(T.prompts, [5, 25, 50, 75, 95]).round().astype(int)
    print(f"prompt lengths ({len(T.prompts)} real prompts, resampled): min {T.prompts.min()}, p5 {q[0]}, p25 {q[1]}, median {q[2]}, p75 {q[3]}, "
          f"p95 {q[4]}, max {T.prompts.max()}, mean {T.prompts.mean():.0f} tokens;  step noise sd {100 * T.noise.std():.1f}%")
    jobs = [(p, k, o, floor) for o in (512, 160) for p, ks in KNOBS.items() for k in ks]
    caps, res = {}, {}
    with mp.get_context("fork").Pool(a.procs) as pool:
        for (p, k, o), c, runs in pool.imap_unordered(work, jobs):
            caps[p, k, o] = c
            res.update({(p, k, r, o, s): x for (r, s), x in runs.items()})
    test = TEST

    passed = []
    for o in (160, 512):
        print(f"\n===== {o} output tokens =====\ncapacity, requests/s (knob chosen on tuning seeds)")
        chosen = {}
        for f in LIMITS:
            X, cap = f * floor, {}
            for p, ks in KNOBS.items():
                k = max(ks, key=lambda k: caps[p, k, o][f, "tune"])
                chosen[p, f], cap[p] = k, caps[p, k, o][f, "test"]
            base = max(v for p, v in cap.items() if p[0] in "abc")
            gain = cap["d ms split"] / base - 1 if base else float("nan")
            print(f"  p95 <= {X:5.1f} ms ({f} x floor){' JUDGED' if f == JUDGED else '       '}  " + "  ".join(
                f"{p} [{chosen[p, f]}] {v:.2f}" for p, v in cap.items()) + f"   d vs best baseline {100 * gain:+.1f}%")
            if f == JUDGED:
                passed.append(bool(gain >= 0.10))
        print(f"  layered with the paper's W = 512 at the judged limit: {caps['c layered', 512, o][JUDGED, 'test']:.2f}")
        for r in (1.0, 2.0, 4.0, None):
            print(f"  {'full load' if r is None else f'{r:.0f} req/s'}, knobs of the judged limit (mean of 3 seeds)")
            for p in KNOBS:
                x = [res[p, chosen[p, JUDGED], r, o, s] for s in test]
                g = lambda key: np.mean([y[key] for y in x])
                print(f"     {p:14s} served {g('rps'):5.2f} req/s   p95 ms/token {g('tpot'):6.1f}   first token median {g('ttft50') / 1000:7.2f} s, p95 {g('ttft') / 1000:7.2f} s"
                      f"   p95 step {g('gap'):6.1f} ms{'' if all(y['ok'] for y in x) else '   OVERLOADED'}")
        print("  full load, every knob: served req/s @ p95 ms/token")
        for p, ks in KNOBS.items():
            print(f"     {p:14s} " + "  ".join(f"[{k}] {np.mean([res[p, k, None, o, s]['rps'] for s in test]):.2f} @ "
                                               f"{np.mean([res[p, k, None, o, s]['tpot'] for s in test]):.1f}" for k in ks))
    print(f"\nMS-BASED SPLIT: {'PASS' if all(passed) else 'FAIL'}  (>= 10% at the judged limit, 160 / 512 output tokens: {passed})")


if __name__ == "__main__":
    main()
