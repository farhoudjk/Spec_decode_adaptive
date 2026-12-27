"""Step 2: gpt-oss-120b, native 4-bit (MXFP4, Marlin kernel), 128 experts, 36 layers, EAGLE3 head lmsys/EAGLE3-gpt-oss-120b-bf16.
python3 revision/run_120b.py prompts | run 8 | run 16 | run 32 | time 8      ->  results_revision/big/

RULES, written and pushed before any 120b data exists. PASS MARK (fixed by the user): (c) >= 1.20x over the best of a, b, d
at 32 AND 48 slots, at 4 AND 16 requests: all four cells. Slots are a condition, not a knob. No rescue. Real wall time.
 (a) EAGLE3, a full step every time, with an expert cache     (b) drafts from GPU experts only, then a full step
 (c) ours: EAGLE3 steps on GPU experts only, then a full step (d) best of a and b with missing experts run on the CPU
 - Slots S = 32, 48, 64, 84 experts per layer on the GPU. In (b) and (c) the drafting experts are the first M <= S by router
   weight in the last full step, FIXED until the next one. 64 and 84 slots are reported, not judged.
 - New prompts: MBPP (code), ShareGPT (chat), SQuAD (QA), none used in any earlier run. 2/7 for tuning, the rest for the test.
   Everything tunable (tree, draft length, M, T, cache rule, prefetch) is chosen per cell on tuning prompts.
 - The 80 GB GPU: the user has to approve renting it. Until then this script runs on the A40 with some layers' experts
   streamed from CPU memory. The text, run lengths and expert choices do not depend on the GPU. The times do: the A40
   verdict is labelled as such and the times must be measured again on the 80 GB GPU before the step counts as judged."""
import glob
import json
import os
import pickle
import random
import sys
import time

import numpy as np

import run_cheap as C
import server

MODEL, DRAFT = "openai/gpt-oss-120b", "lmsys/EAGLE3-gpt-oss-120b-bf16"
out = os.path.abspath("results_revision/big")
C.out = out
LIMITS, GEN, KEEP, STARTS = (32, 48, 64, 84), 64, 48, (32, 96)
BATCHES = {16: (4, 10), 4: (8, 20)}
STATES = 112


def prompts():
    from datasets import load_dataset
    from specloop_rt.real_corpus import build_corpus
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    used = {t for seed in (0, 1, 2) for k in ("rag", "chat") for t in build_corpus(k, 700, seed=seed)}
    code = [f"{x['text']}\n\nThe function must pass these tests:\n" + "\n".join(x["test_list"]) for x in load_dataset("google-research-datasets/mbpp", split="test")]
    random.Random(7).shuffle(code)
    per = []
    for texts in (code, build_corpus("rag", 1500, seed=7), build_corpus("chat", 1500, seed=7)):
        texts = [t for t in dict.fromkeys(texts) if t not in used]
        ids = (tok.apply_chat_template([{"role": "user", "content": t}], add_generation_prompt=True, tokenize=True, return_dict=False) for t in texts)
        keep = []
        for x in ids:
            if len(x) <= 350:
                keep.append(x)
            if len(keep) == 60:
                break
        per.append(keep)
    pool = [x for row in zip(*per) for x in row]
    json.dump(pool, open(f"{out}/raw.prompts.json", "w"))
    print(len(pool), "new prompts, median", int(np.median([len(x) for x in pool])), "tokens")


def launch(N, tag=""):
    streamed = int(os.environ.get("GPU_LAYERS", "18"))  # 0 = all experts on the GPU (80 GB)
    env = {"REV_MARLIN": "1", "REV_TREE_OUT": f"{out}/raw.{tag}steps_N{N}", "REV_NATIVE": f"{out}/raw.{tag}native_N{N}",
           "REV_LIMITS": " ".join(map(str, LIMITS)), "SGLANG_SWA_EVICTION_INTERVAL": "32", "REV_GPU_LAYERS": str(streamed),
           "REV_BURN_SIZE": "6144", "REV_BURN": "32"}
    proc = server.launch(C.PORT, f"{out}/{tag}server_N{N}.log", env, [
        "--moe-runner-backend", "marlin", "--mem-fraction-static", os.environ.get("BIG_MEM", "0.93"), "--max-running-requests", "16",
        "--disable-radix-cache", "--skip-server-warmup", "--watchdog-timeout", "7200", "--model-loader-extra-config", '{"enable_multithread_load": false}',
        "--weight-loader-drop-cache-after-load", "--cuda-graph-backend-decode", "disabled",
        "--cuda-graph-backend-prefill", "disabled", "--chunked-prefill-size", "8192", "--max-prefill-tokens", "8192", "--dtype", "bfloat16",
        "--speculative-algorithm", "EAGLE3", "--speculative-draft-model-path", DRAFT, "--speculative-num-steps", "4",
        "--speculative-eagle-topk", "8", "--speculative-num-draft-tokens", str(N)], model=MODEL)
    server.wait_for_server(C.PORT, proc, timeout_s=3000)
    return proc


def make_plan(refs, pool):
    states = [[p + r[:s] for s in STARTS] for p, r in zip(pool, refs) if len(r) >= max(STARTS) + GEN][:STATES]
    assert len(states) == STATES, len(states)
    cut, plan = STATES * 2 // 7, []
    for n, counts in BATCHES.items():
        for split, part, count in (("tune", states[:cut], counts[0]), ("test", states[cut:], counts[1])):
            flat = [x[k] for k in range(len(STARTS)) for x in part]
            groups = [flat[i:i + n] for i in range(0, len(flat) // n * n, n)]
            step = max(1, len(groups) // count)
            plan += [(n, f"{split}{j}", g) for j, g in enumerate(groups[::step][:count])]
    return plan


def run(N):
    path = f"{out}/raw.texts_N{N}.jsonl"
    for f in glob.glob(f"{out}/raw.steps_N{N}*") + glob.glob(f"{out}/raw.native_N{N}*") + [path] * os.path.exists(path):
        os.remove(f)
    t0 = time.time()
    say = lambda *x: print(f"[{time.time() - t0:5.0f} s] tree {N}:", *x, flush=True)
    proc = launch(N)
    say("server up")
    try:
        if not os.path.exists(f"{out}/raw.plan.json"):
            pool, refs = json.load(open(f"{out}/raw.prompts.json")), []
            for i in range(0, len(pool), 16):
                got = C.post(pool[i:i + 16], 160, timeout=1800)
                refs += [g["output_ids"] for g in got]
                if i == 0:
                    say("first answers:", [g["text"][:120] for g in got[:3]], "accepted per step", [round(g["meta_info"].get("spec_accept_length", 0), 2) for g in got[:6]])
                good = sum(len(r) >= max(STARTS) + GEN for r in refs)
                if good >= STATES:
                    break
            say(len(refs), "full-model answers,", good, "long enough")
            json.dump(make_plan(refs, pool), open(f"{out}/raw.plan.json", "w"))
        plan = json.load(open(f"{out}/raw.plan.json"))
        if N < 32:
            for n in (16, 4):
                for n_, b, ids in [p for p in plan if p[0] == n and p[1].startswith("tune")][:3]:
                    C.post(ids, 8, [f"conf|n{n}|{b}|{i}" for i in range(n)], timeout=3000)
                say("timed passes, requests", n)
        todo = []
        with open(path, "a") as f:
            for j, (n, b, ids) in enumerate(plan):
                for M in ((0,) if N == 32 else [LIMITS[o] for o in np.random.default_rng(j).permutation(len(LIMITS))]):
                    rid = [f"F{M}|n{n}|{b}|{i}" for i in range(n)]
                    for r, x, g in zip(rid, ids, C.post(ids, GEN, rid, timeout=1800)):
                        f.write(json.dumps({"rid": r, "out": g["output_ids"]}) + "\n")
                        todo.append((f"S|{r.replace('|', '/')}|0|0", x + g["output_ids"][:KEEP]))
                    f.flush()
                if j % 6 == 5:
                    say(f"{j + 1} of {len(plan)} batches")
        if N < 32:
            for i in range(0, len(todo), 12):
                part = todo[i:i + 12]
                C.post([x for _, x in part], 1, [r for r, _ in part], timeout=1800)
            say(len(todo), "texts scored")
        C.post([plan[-1][2][0]], 8)  # flushes the last records
    finally:
        server.stop_server(proc, C.PORT)


def timed(N):
    """only the timed passes, with the corrected timing (loading kept out of the timed passes)"""
    for f in glob.glob(f"{out}/raw.retime_*_N{N}*"):
        os.remove(f)
    proc = launch(N, "retime_")
    try:
        plan = json.load(open(f"{out}/raw.plan.json"))
        for n in (16, 4):
            for n_, b, ids in [p for p in plan if p[0] == n and p[1].startswith("tune")][:3]:
                t = time.time()
                C.post(ids, 8, [f"conf|n{n}|{b}|{i}" for i in range(n)], timeout=3000)
                print(f"tree {N}, {n} requests, {b}: {time.time() - t:.0f} s", flush=True)
    finally:
        server.stop_server(proc, C.PORT)


if __name__ == "__main__":
    os.makedirs(out, exist_ok=True)
    prompts() if sys.argv[1] == "prompts" else {"run": run, "time": timed}[sys.argv[1]](int(sys.argv[2]))
