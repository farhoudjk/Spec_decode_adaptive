"""Step 1: gpt-oss-20b on its native 4-bit (MXFP4) weights, A40. BACKEND=marlin (default) or triton_kernel.
python3 revision/run_native.py text|time  ->  results_revision/native/
text  the native server scores texts that the bf16 model wrote and scored before: how often is its top token the same?
time  real pass times at every expert limit, few-expert hook included, on the same real batches as the bf16 timing"""
import glob
import json
import os
import pickle
import sys
import time

import numpy as np

import run_cheap as C
import run_fixed as F
import server
from presets import PRESETS

out = os.path.abspath("results_revision/native")
C.out = out
BACKEND = os.environ.get("BACKEND", "marlin")


def launch(log, env, N=8, more=()):
    proc = server.launch(C.PORT, f"{out}/{BACKEND}{os.environ.get("TAG", "")}_{log}", {**env, **({"REV_MARLIN": "1"} if BACKEND == "marlin" else {})}, [
        "--moe-runner-backend", BACKEND, "--mem-fraction-static", "0.80", "--max-running-requests", "18", "--disable-radix-cache",
        "--skip-server-warmup", "--watchdog-timeout", "7200", "--cuda-graph-backend-decode", "disabled", "--cuda-graph-backend-prefill",
        "disabled", "--chunked-prefill-size", "16384", "--max-prefill-tokens", "16384", *(["--speculative-algorithm", "EAGLE3", "--speculative-draft-model-path", PRESETS["gptoss"]["draft"],
        "--speculative-num-steps", "4", "--speculative-eagle-topk", "8", "--speculative-num-draft-tokens", str(N)] if N else []), *more])
    server.wait_for_server(C.PORT, proc, timeout_s=1800)
    return proc


def text():
    """top token of the native 4-bit model against the bf16 model's, on 336 full-model-like texts (M = 20 and M = 8 runs)"""
    d = pickle.load(open("results_revision/offload/raw.data.pkl", "rb"))["texts"]
    keys = [k for k in sorted(d) if "|test" in k and k.startswith("N8|F20")]
    proc = launch("server_text.log", {}, N=0)
    try:
        same, gaps, where = [], [], []
        for rep in range(2):
            for i in range(0, len(keys), 8):
                part = [d[k] for k in keys[i:i + 8]]
                res = C.post([r["start"] + r["out"][:48] for r in part], 1, return_logprob=True, top_logprobs_num=2,
                             logprob_start_len=[len(r["start"]) - 1 for r in part])
                for r, g in zip(part, res):
                    top = g["meta_info"]["input_top_logprobs"][-48:]
                    mine = [x[0][1] for x in top]
                    r.setdefault("native", []).append(mine)
                    if rep == 0:
                        for a, b, x in zip(mine, r["full"], top):
                            same.append(a == b)
                            if a != b:
                                gaps.append(x[0][0] - x[1][0])
        again = np.mean([a == b for k in keys for a, b in zip(*d[k]["native"])])
        starts = [d[k]["start"] for k in keys[:48]]
        texts = [g["text"] for i in range(0, 48, 16) for g in C.post(starts[i:i + 16], 120)]
    finally:
        server.stop_server(proc, C.PORT)
    res = {"texts": len(keys), "tokens": len(same), "same_top_token": float(np.mean(same)), "native_run_twice": float(again),
           "median_gap_where_different": float(np.median(gaps)), "p90_gap": float(np.percentile(gaps, 90)), "samples": [t[:300] for t in texts[:3]]}
    json.dump(res, open(f"{out}/text_{BACKEND}{os.environ.get("TAG", "")}.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


def timing():
    plan = F.batches()
    for f in glob.glob(f"{out}/raw.steps*") + glob.glob(f"{out}/raw.native*"):
        os.remove(f)
    for N in (8, 16):
        t0 = time.time()
        proc = launch(f"server_time_N{N}.log", {"REV_TREE_OUT": f"{out}/raw.steps_N{N}", "REV_NATIVE": f"{out}/raw.native_N{N}"}, N)
        try:
            for n in (16, 4):
                for (_, b), ids in [x for x in plan.items() if x[0][0] == n and x[0][1].startswith("tune")][:4]:
                    C.post(ids, 64, [f"conf|n{n}|{b}|{i}" for i in range(n)])
                    if b == "tune0":
                        for M in (0, 8, 12, 16, 20):
                            got = C.post(ids, 64, [f"F{M}|n{n}|{b}|{i}" for i in range(n)])
            C.post([plan[4, "tune0"][0]], 8)
        finally:
            server.stop_server(proc, C.PORT)
        print(f"tree {N}: {time.time() - t0:.0f} s", flush=True)
    rows = [json.loads(l) for N in (8, 16) for l in open(f"{out}/raw.native_N{N}")]
    json.dump([r for r in rows if "timing" in r], open(f"{out}/timing_{BACKEND}.json", "w"))
    report()


def report():
    rows = json.load(open(f"{out}/timing_{BACKEND}.json"))
    old = [f for f in pickle.load(open("results_revision/offload/raw.data.pkl", "rb"))["fixed"] if f.get("timing")]

    def table(rs):
        t = {}
        for r in rs:
            for c in r["cells"]:
                t.setdefault((c["kind"], r["n"], c["q"], c["M"]), []).append([*np.median(c["ms"], 0), (np.array(c["loads"]) > 0).sum(1).mean()])
        return {k: np.mean(v, 0) for k, v in t.items()}
    new, bf = table(rows), table(old)
    print(f"GPU ms per pass [ms inside experts], native 4-bit ({BACKEND}) against bf16 with tuned kernels, same batches")
    for k in sorted(new, key=lambda k: (k[0], -k[1], k[2], k[3] or 99)):
        v, w = new[k], bf[k]
        print(f"  {k[0]:8s} {k[1]:2d} requests x {k[2]:2d} tokens, M={k[3] or 'all'}: 4-bit {v[0]:6.1f} [{v[1]:5.1f}] wall {v[3]:6.1f} | bf16 {w[0]:6.1f} [{w[1]:5.1f}] | "
              f"4-bit/bf16 {v[0] / w[0]:.2f} [{v[1] / w[1]:.2f}]  experts {v[4]:.1f}  clean {v[2]:.0f}")
    print("full step reproduces the bf16 model's text at", {n: round(float(np.mean([list(r['agree'].values()) for r in rows if r['n'] == n])), 4) for n in (16, 4)})


if __name__ == "__main__":
    os.makedirs(out, exist_ok=True)
    {"text": text, "time": timing, "report": report}[sys.argv[1]]()
