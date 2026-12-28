"""Test H: the placement pattern on new prompts. python3 revision/new_prompts_test.py prompts | run <layers> | report | compact <layers>
(LLAMA_SERVER, GGUF as in run_map.py; run order 0, 6, 12, 3)

RULES (Feri, approved by Farhoud, 2026-12-28 8:42 AM Toronto), pushed before any run of this test. No rescue.
Why: the placement test (A, B, C: all FAIL) showed a pattern that nobody had predicted. It was seen after looking at that data, so that
 data cannot prove it. This test asks for it again, on prompts that no earlier run has used.
Runs: gpt-oss-20b, expert layers on the CPU 0, 6, 12 and 3 of 24. None, 2, 4, 8 tokens checked; 1, 4, 16 requests; code, chat, QA. Same
 flags as the placement test: op-offload OFF, --no-host, 8 threads, slots 0..n-1. Three parts per workload, all of them test prompts.
Gain of size k = mean tok/s of the 9 cells with size k / mean tok/s of the 9 cells without speculation, minus 1, the three parts pooled.
 The sizes are fixed here, so nothing is tuned.
PASS only if both are true:
 1. Size 4 gains at least +15% at 0 layers, and less than 0% at 6 and at 12 layers.
 2. Size 2 is faster than size 4 at 6 and at 12 layers.
Information only: 3 layers; each part alone; size 8; the 95% interval from resampling batches (the same batches for every size); step time
 and tokens per step, both divided by no speculation.
Prompts: MBPP, ShareGPT and SQuAD, at most 350 tokens, as in run_map.py. A prompt found in any earlier raw.*prompts*.json under
 results_revision, or in the older corpus of seeds 0, 1, 2, is left out.
FIX, 2026-12-28 10:20 AM Toronto, before any data: prompts are compared by the user's text. The chat template writes today's date into every
 prompt, so comparing token ids missed prompts of the day before: 74 of the first 450 had been used. They were drawn again."""
import csv
import glob
import json
import os
import random
import sys

import numpy as np

import run_map as M
from predict_map import sum_steps

EARLIER = "results_revision"
M.OUT = os.environ.get("H_OUT", "results_revision/map/h")
LAYERS, REQS, SIZES, WORK, PARTS = (0, 3, 6, 12), (1, 4, 16), M.SIZES, M.WORK, M.PARTS
CELLS = [(w, n) for w in WORK for n in REQS]


def token_lists(x):
    """every list of token ids in a prompt file, however it is nested"""
    if isinstance(x, dict):
        x = list(x.values())
    if isinstance(x, list):
        if x and all(isinstance(t, int) for t in x):
            yield tuple(x)
        else:
            for y in x:
                yield from token_lists(y)


def prompts():
    from datasets import load_dataset
    from specloop_rt.real_corpus import build_corpus
    from transformers import AutoTokenizer
    target = f"{M.OUT}/raw.prompts.json"
    assert not os.path.exists(target), "prompts exist already: do not draw them twice"
    files = [f for f in glob.glob(f"{EARLIER}/**/raw.*prompts*.json", recursive=True) if not f.startswith(M.OUT + "/")]
    tok = AutoTokenizer.from_pretrained("openai/gpt-oss-120b")
    text = lambda ids: tok.decode(ids).split("<|start|>user<|message|>", 1)[1]
    old = {text(p) for f in files for p in token_lists(json.load(open(f)))}
    assert any(f == f"{EARLIER}/map/raw.prompts.json" for f in files) and len(old) >= 450, "the prompts of the map were not found"
    used = {t for seed in (0, 1, 2) for k in ("rag", "chat") for t in build_corpus(k, 700, seed=seed)}
    code = []
    for split in ("test", "train"):  # train only if the test split runs out
        x = [f"{x['text']}\n\nThe function must pass these tests:\n" + "\n".join(x["test_list"]) for x in load_dataset("google-research-datasets/mbpp", split=split)]
        random.Random(28).shuffle(x)
        code += x
    res = {}
    for name, texts in (("code", code), ("chat", build_corpus("chat", 4000, seed=28)), ("qa", build_corpus("rag", 4000, seed=28))):
        keep, seen = [], 0
        for t in dict.fromkeys(texts):
            x = tok.apply_chat_template([{"role": "user", "content": t}], add_generation_prompt=True, tokenize=True, return_dict=False)
            if t in used or text(x) in old:
                seen += 1
            elif len(x) <= 350:
                keep.append(x)
            if len(keep) == M.PER_PART * len(PARTS):
                break
        assert len(keep) == M.PER_PART * len(PARTS), (name, len(keep))
        res[name] = {p: keep[i * M.PER_PART:(i + 1) * M.PER_PART] for i, p in enumerate(PARTS)}
        print(f"{name}: {len(keep)} new prompts, median {int(np.median([len(x) for x in keep]))} tokens; {seen} earlier prompts met and left out")
    new = [text(p) for w in res.values() for part in w.values() for p in part]
    print(f"{len(files)} earlier prompt files with {len(old)} different prompts; new prompts also in them: {len(set(new) & old)}; new prompts used twice: {len(new) - len(set(new))}")
    assert not set(new) & old and len(new) == len(set(new))
    os.makedirs(M.OUT, exist_ok=True)
    json.dump(res, open(target, "w"))


def load(p):
    path = M.raw("20b", f"_h{p}")
    rows = [json.loads(l) for l in open(path)] if os.path.exists(path) else []
    return rows if len({(r["part"], r["size"]) for r in rows}) == len(PARTS) * len(SIZES) else None


def table(rows):
    """[part, work, requests, size] -> batches in prompt order: tokens, seconds, steps"""
    d = {}
    for r in rows:
        a, b = max(x[0] for x in r["times"]), min(x[-1] for x in r["times"])
        steps = np.mean([sum_steps(x, s, a, b) if r["size"] else len({v for v in x if a < v <= b}) for x, s in zip(r["times"], r["steps"])])
        d.setdefault((r["part"], r["work"], r["n"], r["size"]), []).append((r["decode_tokens"], r["decode_s"], steps))
    return d


def gains(d, parts=PARTS, rng=None):
    """gain of every size over no speculation; rng: batches of every cell resampled, the same ones for every size"""
    v = {k: [] for k in SIZES}
    for w, n in CELLS:
        x = {k: np.array([b for p in parts for b in d[p, w, n, k]]) for k in SIZES}
        assert len({len(y) for y in x.values()}) == 1
        i = np.arange(len(x[0])) if rng is None else rng.integers(len(x[0]), size=len(x[0]))
        for k in SIZES:
            v[k].append(x[k][i, 0].sum() / x[k][i, 1].sum())
    return {k: np.mean(v[k]) / np.mean(v[0]) - 1 for k in SIZES[1:]}


def report():
    print("TEST H: the placement pattern on new prompts. gpt-oss-20b, llama.cpp, A40 + 8 CPU threads, op-offload OFF")
    g = {}
    for p in LAYERS:
        if not (rows := load(p)):
            print(f"\n{p} CPU layers: not finished")
            continue
        assert not any(r["offload"] for r in rows)
        d, rng = table(rows), np.random.default_rng(0)
        g[p], boot, each = gains(d), [gains(d, rng=rng) for _ in range(2000)], [gains(d, (q,)) for q in PARTS]
        print(f"\n{p} CPU layers" + (" (information only)" if p == 3 else ""))
        for k in SIZES[1:]:
            lo, hi = np.percentile([b[k] for b in boot], [2.5, 97.5])
            print(f"  size {k}: gain {100 * g[p][k]:+6.1f}%  95% interval [{100 * lo:+.1f}, {100 * hi:+.1f}]  parts alone: " + ", ".join(f"{100 * e[k]:+.1f}" for e in each))
        for k in SIZES[1:]:
            out = []
            for n in REQS:
                s = {z: np.array([b for q in PARTS for w in WORK for b in d[q, w, n, z]]).sum(0) for z in (0, k)}
                out.append(f"{n} requests: time x{s[k][1] / s[k][2] / (s[0][1] / s[0][2]):.2f}, tokens x{s[k][0] / s[k][2] / (s[0][0] / s[0][2]):.2f}")
            print(f"  size {k}, one step against no speculation: " + "; ".join(out))
    if not {0, 6, 12} <= set(g):
        print("\nNo verdict yet: needs 0, 6 and 12 layers")
        return
    one = g[0][4] >= .15 and g[6][4] < 0 and g[12][4] < 0
    two = g[6][2] > g[6][4] and g[12][2] > g[12][4]
    print(f"\n1. size 4 gains >= 15% at 0 layers and loses at 6 and 12: {one}\n2. size 2 is faster than size 4 at 6 and 12: {two}\nTEST H: {'PASS' if one and two else 'FAIL'}")


def compact(p):
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow("setup,tag,part,size,work,n,decode_tokens,decode_s,steps,drafted,accepted".split(","))
    for r in load(p):
        steps = table([r])[r["part"], r["work"], r["n"], r["size"]][0][2]
        s = [x for q in r["steps"] for x in q]
        out.writerow(["20b", f"_h{p}", r["part"], r["size"], r["work"], r["n"], r["decode_tokens"], round(r["decode_s"], 4), round(steps, 2), sum(x[0] for x in s), sum(x[1] for x in s)])


if __name__ == "__main__":
    if sys.argv[1] == "run":
        p = int(sys.argv[2])
        assert p in LAYERS and M.THREADS == "8" and os.path.exists(f"{M.OUT}/raw.prompts.json")
        M.run("20b", False, f"_h{p}", p, REQS)
    elif sys.argv[1] == "compact":
        compact(int(sys.argv[2]))
    else:
        {"prompts": prompts, "report": report}[sys.argv[1]]()
