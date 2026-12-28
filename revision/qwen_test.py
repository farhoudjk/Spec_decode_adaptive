"""Test Q: does the draft win also turn into a loss with experts on the CPU for a second model family?
python3 revision/qwen_test.py prompts | gate | run <layers> | report | compact <layers>
(LLAMA_SERVER, GGUF as in run_map.py, where GGUF holds qwen3-30b-a3b-q4_k_m.gguf and eagle3-qwen.gguf; run order 0, 12, 24, 6, 48)

RULES (Feri, approved by Farhoud, 2026-12-28 2:11 PM Toronto), pushed before any Qwen speed was measured. No rescue.
Model: Qwen3-30B-A3B-Instruct-2507, Q4_K_M (unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF). Draft head: lmsys/SGLang-EAGLE3-Qwen3-30B-A3B-
 Instruct-2507-SpecForge-Nex, converted with convert_hf_to_gguf.py, bf16, always on the GPU. Same llama.cpp build and flags as test H:
 op-offload OFF, --no-host, 8 threads, slots 0..n-1, greedy, 256 tokens. 48 layers.
GATE, before any speed run; if it fails, Q stops:
 1. No speculation, all experts on the GPU, 24 prompts (8 code, 8 chat, 8 QA), up to 256 tokens: at least 22 texts are normal, no loops, no garbage.
 2. Size 8, same prompts: at least 1.0 accepted draft token per step on average.
 3. GPU memory at 0 CPU layers and 16 requests with the draft head: it must fit.
Runs: 0, 12, 24, then 6 and 48 expert layers on the CPU (6, 48: information only). None, 2, 4, 8 tokens checked; 1, 4, 16 requests; code, chat, QA.
Prompts: the user texts of test H with Qwen's own chat template, same three parts. Over 350 tokens: replaced in the same part, counted.
k = the drafting size (2, 4, 8) with the highest mean speed over the 9 cells at 0 CPU layers, on part "tune" only.
Gain of k = mean tok/s of the 9 cells with k / mean without speculation, minus 1, on test0 and test1 pooled.
PASS if the gain of k is >= +5% at 0 layers, and below 0% at 12 and at 24 layers.
NO TEST if the gain of k at 0 layers is below +5%: speculation does not pay on the GPU, so there is no win to lose. Not counted as support.
Everything else is a FAIL.
Information only: 6 and 48 layers, the other sizes, 95% intervals, step time and tokens per step relative to no speculation.

Exact definition of gate 1, so that it can decide by itself (written before any Qwen text was seen). The answer may end by itself. A text is
 normal if: it is not empty and has no broken characters; it does not end in a loop (one block of 1-40 tokens repeated so that the
 repeats cover more than 48 tokens); at least half of its 4-token groups are different; a code answer contains "def "."""
import csv
import json
import os
import random
import re
import subprocess
import sys
import time

import numpy as np
import requests

import new_prompts_test as H
import run_map as M

HFILE = "results_revision/map/h/raw.prompts.json"
M.OUT = os.environ.get("Q_OUT", "results_revision/map/q")
LAYERS, REQS, SIZES, WORK, PARTS, TEST = (0, 6, 12, 24, 48), H.REQS, M.SIZES, M.WORK, M.PARTS, ("test0", "test1")
QWEN = "Qwen/Qwen3-30B-A3B-Instruct-2507"

_command = M.command
M.command = lambda *a, **k: [x.replace("gpt-oss-qwen.gguf", "qwen3-30b-a3b-q4_k_m.gguf") for x in _command(*a, **k)]


def prompts():
    from datasets import load_dataset
    from specloop_rt.real_corpus import build_corpus
    from transformers import AutoTokenizer
    target = f"{M.OUT}/raw.prompts.json"
    assert not os.path.exists(target), "prompts exist already"
    oss, qwen = AutoTokenizer.from_pretrained("openai/gpt-oss-120b"), AutoTokenizer.from_pretrained(QWEN)
    text = lambda ids: oss.decode(ids).split("<|start|>user<|message|>", 1)[1].rsplit("<|end|>", 1)[0]
    ids = lambda t: qwen.apply_chat_template([{"role": "user", "content": t}], add_generation_prompt=True, tokenize=True, return_dict=False)
    h = {w: {p: [text(x) for x in v] for p, v in parts.items()} for w, parts in json.load(open(HFILE)).items()}
    used = {t for parts in h.values() for v in parts.values() for t in v}
    for f in ("results_revision/map/raw.prompts.json", "results_revision/big/raw.prompts.json"):
        used |= {text(x) for x in H.token_lists(json.load(open(f)))}
    used |= {t for seed in (0, 1, 2) for k in ("rag", "chat") for t in build_corpus(k, 700, seed=seed)}

    def spare(w):
        if w == "code":
            x = [f"{x['text']}\n\nThe function must pass these tests:\n" + "\n".join(x["test_list"]) for x in load_dataset("google-research-datasets/mbpp", split="train")]
            random.Random(30).shuffle(x)
        else:
            x = build_corpus({"chat": "chat", "qa": "rag"}[w], 4000, seed=30)
        yield from (t for t in dict.fromkeys(x) if t not in used and len(ids(t)) <= 350)

    res = {}
    for w, parts in h.items():
        extra, res[w] = spare(w), {}
        for p, v in parts.items():
            new = [t if len(ids(t)) <= 350 else next(extra) for t in v]
            res[w][p] = [ids(t) for t in new]
            print(f"{w} {p}: {len(v)} texts of test H, {sum(a != b for a, b in zip(v, new))} replaced (over 350 tokens), median {int(np.median([len(x) for x in res[w][p]]))} tokens")
    flat = [tuple(x) for parts in res.values() for v in parts.values() for x in v]
    assert len(set(flat)) == len(flat) == 450 and max(map(len, flat)) <= 350
    print("first prompt starts:", repr(qwen.decode(flat[0][:3])), " ends:", repr(qwen.decode(flat[0][-5:])))
    os.makedirs(M.OUT, exist_ok=True)
    json.dump(res, open(target, "w"))


def normal(text, toks, work):
    if not text.strip() or "\ufffd" in text:
        return "empty or broken characters"
    for n in range(1, 41):
        block, k = toks[-n:], 1
        while len(toks) >= n * (k + 1) and toks[-n * (k + 1):-n * k] == block:
            k += 1
        if k > 1 and n * k > 48:
            return f"loop: {n} tokens x{k}"
    groups = [tuple(toks[i:i + 4]) for i in range(len(toks) - 3)]
    if len(groups) > 20 and len(set(groups)) < .5 * len(groups):
        return "repeats itself"
    return "no code" if work == "code" and "def " not in text else ""


def gate():
    ps = json.load(open(f"{M.OUT}/raw.prompts.json"))
    pick = [(w, x) for w in WORK for x in ps[w]["tune"][:8]]
    p = M.start(M.command("qwen", 0, False, ncmoe=0), f"{M.OUT}/server_gate_0.log")
    texts = []
    try:
        for w, x in pick:
            r = requests.post(f"http://127.0.0.1:{M.PORT}/completion", timeout=600, json={"prompt": x, "n_predict": 256, "temperature": 0, "cache_prompt": False, "return_tokens": True}).json()
            texts.append({"work": w, "text": r["content"], "why": normal(r["content"], r["tokens"], w)})
    finally:
        M.R.stop(p)
    json.dump(texts, open(f"{M.OUT}/raw.gate_texts.json", "w"), ensure_ascii=False, indent=1)
    good = sum(not t["why"] for t in texts)
    print(f"1. normal texts: {good} of {len(texts)} (needs 22); not normal: {[(t['work'], t['why']) for t in texts if t['why']]}")
    p = M.start(M.command("qwen", 8, False, ncmoe=0), f"{M.OUT}/server_gate_8.log")
    try:
        steps = [s for i in range(0, 24, 8) for q in M.batch([x for _, x in pick[i:i + 8]])["steps"] for s in q if s[0] == 7]
        M.batch([x for _, x in pick[:16]])
        mem = int(subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout)
    finally:
        M.R.stop(p)
    acc = np.mean([ok for _, ok in steps])
    print(f"2. accepted draft tokens per step at size 8: {acc:.2f} (needs 1.0), {len(steps)} steps")
    print(f"3. GPU memory at 0 CPU layers, 16 requests, with draft head: {mem / 1024:.1f} of 45.0 GiB: fits")
    ok = good >= 22 and acc >= 1
    print("GATE:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 3)


def load(p):
    path = M.raw("qwen", f"_{p}")
    rows = [json.loads(l) for l in open(path)] if os.path.exists(path) else []
    return rows if len({(r["part"], r["size"]) for r in rows}) == len(PARTS) * len(SIZES) else None


def report():
    print("TEST Q: Qwen3-30B-A3B-Instruct-2507 Q4_K_M, EAGLE3, llama.cpp, A40 + 8 CPU threads, op-offload OFF")
    if not (first := load(0)):
        print("\nNo verdict yet: needs 0 CPU layers first")
        return
    d0 = H.table(first)
    mean = lambda k: np.mean([(lambda x: x[:, 0].sum() / x[:, 1].sum())(np.array(d0["tune", w, n, k])) for w, n in H.CELLS])
    speed = {k: mean(k) for k in SIZES}
    k = max(SIZES[1:], key=lambda z: speed[z])
    print("tuning part, 0 CPU layers, mean tok/s: " + ", ".join(f"{'none' if not z else f'size {z}'} {v:.1f}" for z, v in speed.items()) + f"  ->  k = {k}")
    g = {}
    for p in LAYERS:
        if not (rows := load(p)):
            print(f"\n{p} CPU layers: not finished")
            continue
        assert not any(r["offload"] for r in rows)
        d, rng = H.table(rows), np.random.default_rng(0)
        g[p], boot, each = H.gains(d, TEST), [H.gains(d, TEST, rng) for _ in range(2000)], [H.gains(d, (q,)) for q in PARTS]
        print(f"\n{p} CPU layers" + (" (information only)" if p in (6, 48) else ""))
        for z in SIZES[1:]:
            lo, hi = np.percentile([b[z] for b in boot], [2.5, 97.5])
            print(f"  size {z}{' = k' if z == k else '    '}: gain {100 * g[p][z]:+6.1f}%  95% interval [{100 * lo:+.1f}, {100 * hi:+.1f}]  tune, test0, test1 alone: " + ", ".join(f"{100 * e[z]:+.1f}" for e in each))
        for z in SIZES[1:]:
            out = []
            for n in REQS:
                s = {y: np.array([b for q in TEST for w in WORK for b in d[q, w, n, y]]).sum(0) for y in (0, z)}
                out.append(f"{n} requests: time x{s[z][1] / s[z][2] / (s[0][1] / s[0][2]):.2f}, tokens x{s[z][0] / s[z][2] / (s[0][0] / s[0][2]):.2f}")
            print(f"  size {z}, one step against no speculation: " + "; ".join(out))
    if g[0][k] < .05:
        print(f"\nTEST Q: NO TEST (size {k} gains {100 * g[0][k]:+.1f}% at 0 layers, below +5%)")
    elif {12, 24} <= set(g):
        print(f"\nTEST Q: {'PASS' if g[12][k] < 0 and g[24][k] < 0 else 'FAIL'}  (size {k}: 0 layers {100 * g[0][k]:+.1f}%, 12 layers {100 * g[12][k]:+.1f}%, 24 layers {100 * g[24][k]:+.1f}%)")
    else:
        print("\nNo verdict yet: needs 0, 12 and 24 layers")


def compact(p):
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow("setup,tag,part,size,work,n,decode_tokens,decode_s,steps,drafted,accepted".split(","))
    for r in load(p):
        steps = H.table([r])[r["part"], r["work"], r["n"], r["size"]][0][2]
        s = [x for q in r["steps"] for x in q]
        out.writerow(["qwen", f"_{p}", r["part"], r["size"], r["work"], r["n"], r["decode_tokens"], round(r["decode_s"], 4), round(steps, 2), sum(x[0] for x in s), sum(x[1] for x in s)])


if __name__ == "__main__":
    if sys.argv[1] == "run":
        p = int(sys.argv[2])
        assert p in LAYERS and M.THREADS == "8" and os.path.exists(f"{M.OUT}/raw.prompts.json")
        M.run("qwen", False, f"_{p}", p, REQS)
    elif sys.argv[1] == "compact":
        compact(int(sys.argv[2]))
    else:
        {"prompts": prompts, "gate": gate, "report": report}[sys.argv[1]]()
