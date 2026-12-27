"""Offloaded gpt-oss-20b: cheap EAGLE3 steps on a FIXED set of M GPU experts per layer, then one exact full step.
python3 revision/run_transfer.py ; python3 revision/run_fixed.py ; python3 revision/sim_offload.py
Same prompts, start states and tuning/test batches as run_cheap.py (needs results_revision/cheap/raw.runs.json).
Writes results_revision/offload/raw.data.pkl: texts, the full model's own token at every position, experts per token,
steps with their measured times, router-weight ranks, timing passes."""
import base64
import glob
import json
import os
import pickle
import time

import numpy as np

import run_cheap as C
import server
from presets import PRESETS

out = os.path.abspath("results_revision/offload")
LIMITS, GEN, SCORE = (8, 12, 16, 20), 64, 48


def batches():
    raw, plan = json.load(open("results_revision/cheap/raw.runs.json")), {}
    for k, r in raw.items():
        N, tag, n, b, i = k.split("|")
        if N == "N8" and tag == "full":
            plan.setdefault((int(n[1:]), b), {})[int(i)] = r["start"]
    return {k: [v[i] for i in range(k[0])] for k, v in plan.items()}


def spec(N, plan, limits, conf=0, experts=False):
    for f in glob.glob(f"{out}/raw.steps_N{N}*") + glob.glob(f"{out}/raw.fixed_N{N}*"):
        os.remove(f)
    texts, t0 = {}, time.time()
    proc = C.launch(f"server_N{N}.log", {"REV_TREE_OUT": f"{out}/raw.steps_N{N}", "REV_FIXED": f"{out}/raw.fixed_N{N}",
                                           **({"SGLANG_SWA_EVICTION_INTERVAL": "32"} if N == 32 else {})}, [  # memory only
        "--speculative-algorithm", "EAGLE3", "--speculative-draft-model-path", PRESETS["gptoss"]["draft"],
        "--speculative-num-steps", "4", "--speculative-eagle-topk", "8", "--speculative-num-draft-tokens", str(N),
        *(["--enable-return-routed-experts", "--max-running-requests", "16"] if experts else [])])  # 18 does not fit with trees of 32
    try:
        t1 = time.time()
        for j, ((n, b), ids) in enumerate(plan.items()):
            for o in np.random.default_rng(j).permutation(len(limits)):
                rid = [f"F{limits[o]}|n{n}|{b}|{i}" for i in range(n)]
                for r, x, g in zip(rid, ids, C.post(ids, GEN, rid)):
                    texts[f"N{N}|{r}"] = {"start": x, "out": g["output_ids"]}
        for n in (16, 4):
            for (_, b), ids in [x for x in plan.items() if x[0][0] == n and x[0][1].startswith("tune")][:conf]:
                C.post(ids, GEN, [f"conf|n{n}|{b}|{i}" for i in range(n)])
        C.post([plan[4, "tune0"][0]], 8)  # flushes the last records
        print(f"tree {N}: start {t1 - t0:.0f} s, runs {time.time() - t1:.0f} s", flush=True)
    finally:
        server.stop_server(proc, C.PORT)
    return texts


def score(texts):
    proc, t0, keys = C.launch("server_plain.log", {}, ["--enable-return-routed-experts"]), time.time(), sorted(texts)
    try:
        for i in range(0, len(keys), 8):
            part = [texts[k] for k in keys[i:i + 8]]
            res = C.post([r["start"] + r["out"][:SCORE] for r in part], 1, return_logprob=True, top_logprobs_num=1,
                         logprob_start_len=[len(r["start"]) - 1 for r in part], return_routed_experts=True)
            for r, g in zip(part, res):
                m = g["meta_info"]
                assert [x[1] for x in m["input_token_logprobs"]][-SCORE:] == r["out"][:SCORE], "logprob alignment"
                r["full"] = [x[0][1] for x in m["input_top_logprobs"][-SCORE:]]
                e = np.frombuffer(base64.b64decode(m["routed_experts"]), np.int32).reshape(-1, 24, 4)
                assert len(e) == len(r["start"]) + SCORE, e.shape
                r["experts"] = e[-SCORE:].astype(np.int8)
        print(f"scored {len(keys)} texts, {time.time() - t0:.0f} s", flush=True)
    finally:
        server.stop_server(proc, C.PORT)


def steps(N):
    rows = []
    for path in glob.glob(f"{out}/raw.steps_N{N}.*"):
        with open(path, "rb") as f:
            while True:
                try:
                    r = pickle.load(f)
                except EOFError:
                    break
                if "accept_len" in r and r["rids"][0].startswith("F"):
                    r["N"] = N
                    rows.append(r)
    return rows


def rebuild(N, plan):
    """the answers of a finished run from its recorded steps: every token fed on an accepted path, in order"""
    path = {}
    for s in steps(N):
        node = s["token"].reshape(len(s["rids"]), N)
        for q, r in enumerate(s["rids"]):
            path.setdefault(r, []).extend(node[q, s["accept_index"][q, :s["accept_len"][q]] - q * N].tolist())
    out_ = {}
    for r, t in path.items():
        _, n, b, i = r.split("|")
        assert len(t) >= SCORE
        out_[f"N{N}|{r}"] = {"start": plan[int(n[1:]), b][int(i)], "out": t[:GEN]}
    return out_


if __name__ == "__main__":
    os.makedirs(out, exist_ok=True)
    C.out = out
    plan = batches()
    if os.environ.get("SMOKE"):
        plan = {k: v for k, v in plan.items() if k[1] == "tune0"}
    print({n: sum(k[0] == n for k in plan) for n in (16, 4)}, "batches", flush=True)
    texts = {}
    if os.environ.get("RESUME"):  # trees of 8 and 16 are finished
        texts = {**rebuild(8, plan), **rebuild(16, plan)}
        print(len(texts), "texts rebuilt", flush=True)
    else:
        texts.update(spec(8, plan, LIMITS, conf=1 if os.environ.get("SMOKE") else 4))
        if not os.environ.get("SMOKE"):
            texts.update(spec(16, plan, LIMITS, conf=4))
    if not os.environ.get("SMOKE"):
        spec(32, plan, (0,), experts=True)
    score(texts)
    Ns = [int(p.split("_N")[1]) for p in glob.glob(f"{out}/raw.fixed_N*")]
    fixed = [dict(json.loads(l), N=N) for N in Ns for l in open(f"{out}/raw.fixed_N{N}")]
    pickle.dump({"texts": texts, "steps": [s for N in Ns for s in steps(N)], "fixed": fixed}, open(f"{out}/raw.data.pkl", "wb"))
