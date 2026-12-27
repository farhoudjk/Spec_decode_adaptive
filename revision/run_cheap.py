"""Cheap verify steps limited to M experts per layer, then one exact full step (gpt-oss-20b, A40, tuned kernels).
python3 revision/run_cheap.py collect   ->  results_revision/cheap/{runs.json,confirm.json}
python3 revision/run_cheap.py report

PASS MARK (fixed by the user before any result): at 16 running requests, tokens per ms >= 1.20x no-experts with the tuned
kernel. 4 requests are reported, not judged. No rescue.

Method, fixed before any result:
 - Start states: real prompts plus 32 or 96 tokens of the full model's own greedy text. Prefill is exact, so the first new
   token is exact; every later token of a cheap run comes from verify steps limited to M experts per layer. The experts are
   chosen again in each layer and step: router weight (softmax over each token's top 4) summed over all tokens in the pass.
   Drafts come from the real EAGLE3 head, fed by the cheap steps' own states. Trees of 8 or 16 tokens per request.
 - Truth: a plain full-model server reads each cheap text and gives its own top token at every position. Run length = cheap
   tokens before the first one that differs, out of 32. M = all is the control: it shows how often rounding alone differs.
 - After a mismatch the full model's token is put in place and the full model continues from there. Reported: cheap tokens
   after the mismatch that equal this continuation, position by position, until the next difference, and in total.
 - Cycle = T cheap steps + one full step. Output per request = matching cheap tokens + 1 exact token from the full step.
   Time = measured time of those T steps (draft, verify, draft update) + measured full step for the mean number of tokens to
   confirm + the draft update after it. M, tree size and T are chosen on tuning prompts; T may not confirm more than 32 on average.
 - Baseline = best fixed-tree server run with all experts on the same prompts x (no-experts / best static tree) from the tuned
   replay of steps with the same number of requests. Everything runs eagerly, so the baseline has no advantage from graphs."""
import collections
import glob
import json
import os
import pickle
import sys
import time

import numpy as np
import requests

import server
from presets import PRESETS

out = os.path.abspath("results_revision/cheap")
CONFIGS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernel_configs")
LIMITS, TREES, STARTS = (0, 8, 12, 16), (8, 16), (32, 96)
GEN, SCORE, WINDOW = 64, 48, 32
BATCHES = {16: (4, 10), 4: (8, 20)}  # requests -> batches for tuning, batches for the test; disjoint prompts
PORT = 30951


def post(ids, tokens, rid=None, timeout=600, **kw):
    r = requests.post(f"http://127.0.0.1:{PORT}/generate", timeout=timeout, json={
        "input_ids": ids, "sampling_params": {"temperature": 0, "max_new_tokens": tokens, "ignore_eos": tokens == GEN},
        **({"rid": rid} if rid else {}), **kw})
    r.raise_for_status()
    return r.json()


def prompts():
    from specloop_rt.real_corpus import build_corpus
    from transformers import AutoTokenizer
    tok, per = AutoTokenizer.from_pretrained(PRESETS["gptoss"]["model"]), []
    for kind in ("code", "rag", "chat"):
        texts = dict.fromkeys(build_corpus(kind, 164 if kind == "code" else 400, seed=2))
        ids = [tok.apply_chat_template([{"role": "user", "content": t}], add_generation_prompt=True, tokenize=True, return_dict=False)
               for t in texts]
        per.append([x for x in ids if len(x) <= 350][:110])
    return [x for row in zip(*per) for x in row]


def launch(log, env, args):
    proc = server.launch(PORT, f"{out}/{log}", {"SGLANG_MOE_CONFIG_DIR": CONFIGS, **env}, [
        "--mem-fraction-static", "0.965", "--max-running-requests", "18", "--disable-radix-cache", "--skip-server-warmup",
        "--watchdog-timeout", "7200", "--cuda-graph-backend-decode", "disabled", "--cuda-graph-backend-prefill", "disabled", *args])
    server.wait_for_server(PORT, proc, timeout_s=1800)
    return proc


def collect():
    os.makedirs(out, exist_ok=True)
    for f in glob.glob(f"{out}/steps_N*") + glob.glob(f"{out}/confirm_N*"):
        os.remove(f)
    pool, P, runs, plan = prompts(), PRESETS["gptoss"], {}, None
    print(len(pool), "prompts", flush=True)
    for N in TREES:
        proc = launch(f"server_N{N}.log", {"REV_TREE_OUT": f"{out}/steps_N{N}.pkl", "REV_CHEAP": f"{out}/confirm_N{N}.jsonl"}, [
            "--speculative-algorithm", "EAGLE3", "--speculative-draft-model-path", P["draft"], "--speculative-num-steps", "4",
            "--speculative-eagle-topk", "8", "--speculative-num-draft-tokens", str(N)])
        try:
            t0 = time.time()
            if plan is None:
                refs = []
                for i in range(0, len(pool), 16):
                    refs += [r["output_ids"] for r in post(pool[i:i + 16], 180)]
                states = [[p + r[:s] for s in STARTS] for p, r in zip(pool, refs) if len(r) >= max(STARTS) + GEN]
                print(f"{len(states)} prompts with long enough answers, {time.time() - t0:.0f} s", flush=True)
                cut, plan = len(states) * 2 // 7, []
                for n, (tune, test) in BATCHES.items():
                    for split, part, count in (("tune", states[:cut], tune), ("test", states[cut:], test)):
                        flat = [x[k] for k in range(len(STARTS)) for x in part]
                        flat = flat[:len(flat) // n * n]
                        groups = [flat[i:i + n] for i in range(0, len(flat), n)]
                        step = max(1, len(groups) // count)
                        plan += [(n, split, f"{split}{j}", g) for j, g in enumerate(groups[::step][:count])]
                print("batches:", dict(collections.Counter((n, s) for n, s, *_ in plan)), flush=True)
            for j, (n, split, b, ids) in enumerate(plan):
                order = np.random.default_rng(j).permutation(len(LIMITS))
                for M in (LIMITS[o] for o in order):
                    tag = f"M{M}" if M else "full"
                    rid = [f"{tag}|n{n}|{b}|{i}" for i in range(n)]
                    got = post(ids, GEN, rid)
                    for r, x, g in zip(rid, ids, got):
                        runs[f"N{N}|{r}"] = {"start": x, "out": g["output_ids"]}
            for n in BATCHES:
                for n_, _, b, ids in [p for p in plan if p[0] == n and p[1] == "test"][:4]:
                    post(ids, GEN, [f"conf|n{n}|{n}{b}|{i}" for i in range(n)])
            post([pool[0]], 8)  # flushes the last records
            print(f"tree {N}: {time.time() - t0:.0f} s", flush=True)
        finally:
            server.stop_server(proc, PORT)
        json.dump(runs, open(f"{out}/runs.json", "w"))
    score(runs)


def score(runs):
    proc = launch("server_plain.log", {}, [])
    try:
        t0, keys = time.time(), sorted(runs)
        for i in range(0, len(keys), 8):
            part = [runs[k] for k in keys[i:i + 8]]
            res = post([r["start"] + r["out"][:SCORE] for r in part], 1, return_logprob=True, top_logprobs_num=1,
                       logprob_start_len=[len(r["start"]) - 1 for r in part])
            for r, g in zip(part, res):
                m = g["meta_info"]
                assert [x[1] for x in m["input_token_logprobs"]][-SCORE:] == r["out"][:SCORE], "logprob alignment"
                r["full"] = [x[0][1] for x in m["input_top_logprobs"][-SCORE:]]
                r["gap"] = [round(x[0][0] - y[0], 4) for x, y in zip(m["input_top_logprobs"][-SCORE:], m["input_token_logprobs"][-SCORE:])]
        print(f"scored {len(keys)} texts, {time.time() - t0:.0f} s", flush=True)
        todo = []
        for k in keys:
            r = runs[k]
            bad = [j for j in range(1, WINDOW) if r["full"][j] != r["out"][j]]
            if bad:
                todo.append((k, bad[0]))
        for i in range(0, len(todo), 16):
            part = todo[i:i + 16]
            res = post([runs[k]["start"] + runs[k]["out"][:j] + [runs[k]["full"][j]] for k, j in part], WINDOW)
            for (k, _), g in zip(part, res):
                runs[k]["fixed"] = g["output_ids"]
        print(f"continued {len(todo)} texts, {time.time() - t0:.0f} s", flush=True)
    finally:
        server.stop_server(proc, PORT)
    json.dump(runs, open(f"{out}/runs.json", "w"))
    json.dump([dict(json.loads(l), N=N) for N in TREES for l in open(f"{out}/confirm_N{N}.jsonl")], open(f"{out}/confirm.json", "w"))
    steps = [s for N in TREES for s in load_steps(N)]
    json.dump(steps, open(f"{out}/steps.json", "w"))


def load_steps(N):
    rows = []
    for path in glob.glob(f"{out}/steps_N{N}.pkl.*"):
        with open(path, "rb") as f:
            while True:
                try:
                    r = pickle.load(f)
                except EOFError:
                    break
                if "accept_len" in r and "|" in r["rids"][0] and not r["rids"][0].startswith("conf"):
                    rows.append({"N": N, "rids": r["rids"], "accept": r["accept_len"].tolist(), **{
                        k: round(r[k], 3) for k in ("step_ms", "verify_ms", "draft_ms")}})
    return rows


if __name__ == "__main__":
    if sys.argv[1] == "collect":
        collect()
    elif sys.argv[1] == "score":
        score(json.load(open(f"{out}/runs.json")))
    else:
        import cheap_report
        cheap_report.main(out)
