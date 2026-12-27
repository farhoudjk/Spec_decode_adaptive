"""Real server, no simulation: gpt-oss-120b on the A40 with the experts that do not fit computed on the CPU.
python3 revision/run_cpu_server.py run | report      (needs LLAMA_SERVER=<path of llama-server>, GGUF=<folder>)

RULES, pushed before any run.
PREDICTION (fixed by the user): at 16 requests, no speculation is fastest.
Engine: llama.cpp a730967 (CUDA). SGLang with kt-kernel 0.7.3 was checked first and cannot run this model correctly: gpt-oss
 experts have bias terms and kt-kernel's expert interface has no input for them.
EAGLE3 here is a CHAIN, not a branching tree: llama.cpp drafts one token after another. "Trees" of 2, 4 and 8 are matched by
 size: 2, 4, 8 tokens checked per request and step = 1, 3, 7 drafted tokens. Draft head lmsys/EAGLE3-gpt-oss-120b-bf16.
CPU experts: whole layers. The experts of the first NCMOE layers are on the CPU, all other weights on the GPU. NCMOE is the
 smallest number that fits with the draft head and 16 requests, the same for every run, speculation or not.
 --no-op-offload: by default llama.cpp moves CPU experts to the GPU for batches of 32 or more tokens, which would switch the
 experts back to the GPU only in the large speculative runs.
 OP_OFFLOAD=1 (asked for by the user before any run) repeats everything with llama.cpp's default, op-offload on. It also has to
 drop --no-host: llama.cpp only offloads weights in ordinary host memory, not weights repacked for faster CPU kernels.
Load: closed batches of 1, 4 or 16 requests, 256 tokens each, greedy, no early stop. A seed picks the prompts (MBPP, SQuAD,
 ShareGPT) and the run order; all four settings get the same prompts within a seed. 3 seeds.
Reported: output tok/s while decoding (from the last request's first token to the first request's last token: all requests
 active), which decides the prediction, and output tok/s over the whole time including the prompts."""
import json
import os
import random
import subprocess
import sys
import threading
import time

import numpy as np
import requests

OFFLOAD = os.environ.get("OP_OFFLOAD") == "1"
OUT, PORT = "results_revision/cpu_server" + ("/offload_on" if OFFLOAD else ""), 30960
SIZES, REQS, SEEDS, GEN = (0, 2, 4, 8), (1, 4, 16), (0, 1, 2), 256
BATCHES = {1: 3, 4: 2, 16: 1}
NCMOE, THREADS = int(os.environ.get("NCMOE", "12")), os.environ.get("THREADS", "8")


def start(size, log, extra=()):
    g = os.environ["GGUF"]
    cmd = [os.environ["LLAMA_SERVER"], "-m", f"{g}/gpt-oss-120b.gguf", "--port", str(PORT), "-ngl", "999", "--n-cpu-moe", str(NCMOE), "--fit", "off",
           "-np", "16", "-c", str(16 * 768), "-b", "2048", "-ub", "512", "-fa", "on", "-t", THREADS, "-tb", THREADS, *(() if OFFLOAD else ("--no-op-offload", "--no-host")),
           "--load-mode", "none", "--cache-ram", "0", "--no-warmup", "--no-webui", *extra]
    if size:
        cmd += ["--spec-type", "draft-eagle3", "-md", f"{g}/eagle3-120b.gguf", "-ngld", "999", "--spec-draft-n-max", str(size - 1), "--spec-draft-n-min", "0", "--spec-draft-p-min", "0"]
    p = subprocess.Popen(cmd, stdout=open(log, "w"), stderr=subprocess.STDOUT)
    for _ in range(600):
        if p.poll() is not None:
            raise RuntimeError(f"server stopped, see {log}")
        try:
            if requests.get(f"http://127.0.0.1:{PORT}/health", timeout=2).status_code == 200:
                return p
        except requests.RequestException:
            pass
        time.sleep(1)
    raise RuntimeError("server did not start")


def stop(p):
    p.terminate()
    p.wait(60)


def one(ids, gen, seed, res, i):
    times, toks, last = [], [], {}
    with requests.post(f"http://127.0.0.1:{PORT}/completion", stream=True, timeout=3600, json={
            "prompt": ids, "n_predict": gen, "temperature": 0, "ignore_eos": True, "stream": True, "cache_prompt": False, "seed": seed, "return_tokens": True, "timings_per_token": True}) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if line.startswith(b"data: "):
                d = json.loads(line[6:])
                made = (d.get("timings") or {}).get("predicted_n", 0)  # the stream leaves out tokens held back as half characters
                times += [time.time()] * (made - len(times))
                toks += d.get("tokens") or []
                if d.get("stop"):
                    last = d
    res[i] = {"times": times, "tokens": toks, "timings": last.get("timings", {})}


def batch(prompts, gen=GEN, seed=0):
    res, t0 = [None] * len(prompts), time.time()
    th = [threading.Thread(target=one, args=(p, gen, seed, res, i)) for i, p in enumerate(prompts)]
    [t.start() for t in th]
    [t.join() for t in th]
    assert all(r and len(r["times"]) >= gen - 1 for r in res), [r and len(r["times"]) for r in res]
    a, b = max(r["times"][0] for r in res), min(r["times"][-1] for r in res)
    n = sum(sum(a < t <= b for t in r["times"]) for r in res)
    end = max(r["times"][-1] for r in res)
    return {"decode_tokens": n, "decode_s": b - a, "tokens": sum(len(r["times"]) for r in res), "s": end - t0,
            "timings": [r["timings"] for r in res], "out": [r["tokens"] for r in res]}


def prompts(seed):
    pool = json.load(open("results_revision/big/raw.prompts.json"))
    random.Random(seed).shuffle(pool)
    plan, i = [], 0
    for n in REQS:
        for _ in range(BATCHES[n]):
            plan.append((n, pool[i:i + n])); i += n
    return plan


def run():
    os.makedirs(OUT, exist_ok=True)
    path = f"{OUT}/raw.runs.jsonl"
    done = {(r["seed"], r["size"]) for r in map(json.loads, open(path))} if os.path.exists(path) else set()
    for seed in SEEDS:
        for size in random.Random(seed).sample(SIZES, len(SIZES)):
            if (seed, size) in done:
                continue
            t, p = time.time(), start(size, f"{OUT}/server_s{seed}_t{size}.log")
            try:
                batch([[200006, 1000, 1001, 1002]] * 2, 16)
                rows = [{"seed": seed, "size": size, "n": n, "ncmoe": NCMOE, "threads": THREADS, **batch(ids, seed=seed)} for n, ids in prompts(seed)]
            finally:
                stop(p)
            with open(path, "a") as f:
                f.writelines(json.dumps(r) + "\n" for r in rows)
            print(f"seed {seed}, size {size}: {time.time() - t:.0f} s  " + "  ".join(
                f"n={n} {sum(r['decode_tokens'] for r in rows if r['n'] == n) / sum(r['decode_s'] for r in rows if r['n'] == n):.1f} tok/s" for n in REQS), flush=True)


def report():
    rows = [json.loads(l) for l in open(f"{OUT}/raw.runs.jsonl")]
    v = lambda n, z, s, a, b: (lambda x: sum(r[a] for r in x) / sum(r[b] for r in x))([r for r in rows if (r["n"], r["size"], r["seed"]) == (n, z, s)])
    print(f"REAL SERVER, gpt-oss-120b (native 4-bit), A40 + CPU ({rows[0]['threads']} threads), llama.cpp, op-offload {'ON (default)' if OFFLOAD else 'OFF'}. Experts of {rows[0]['ncmoe']} of 36 layers on the CPU.\n"
          "EAGLE3 drafts are chains (llama.cpp has no branching trees); size = tokens checked per request and step. Mean of 3 seeds [each seed]")
    best = {}
    for title, a, b in (("Decoding, all requests active: output tok/s", "decode_tokens", "decode_s"), ("Whole time, prompts included: output tok/s", "tokens", "s")):
        print("\n" + title)
        for n in REQS:
            t = {z: [v(n, z, s, a, b) for s in SEEDS] for z in SIZES}
            for z in SIZES:
                print(f"  {n:2d} requests, {'no speculation' if not z else f'EAGLE3 size {z}':14s}: {np.mean(t[z]):6.1f}  [{', '.join(f'{x:.1f}' for x in t[z])}]   x{np.mean(t[z]) / np.mean(t[0]):.2f} of no speculation")
            if a == "decode_tokens":
                best[n] = max(SIZES, key=lambda z: np.mean(t[z])), [max(SIZES, key=lambda z: t[z][s]) for s in SEEDS]
    print("\nDrafted tokens accepted, and output tokens per step:")
    for z in SIZES[1:]:
        for n in REQS:
            q = [t for r in rows if r["size"] == z and r["n"] == n for t in r["timings"]]
            d, k = sum(t.get("draft_n", 0) for t in q), sum(t.get("draft_n_accepted", 0) for t in q)
            print(f"  size {z}, {n:2d} requests: {100 * k / max(d, 1):.0f}% accepted, {sum(t['predicted_n'] for t in q) / max(1, sum(t['predicted_n'] for t in q) - k):.2f} tokens per step")
    same = [np.mean([x == y for x, y in zip(a, b)]) for r in rows if r["size"] for q in rows if (q["seed"], q["n"], q["size"]) == (r["seed"], r["n"], 0) for a, b in zip(r["out"], q["out"]) if a[:3] == b[:3]]
    print(f"\nFastest setting: " + ", ".join(f"{n} requests: {'no speculation' if not b else f'size {b}'} (per seed {s})" for n, (b, s) in best.items()))
    print(f"PREDICTION 'at 16 requests, no speculation is fastest': {'TRUE' if best[16][0] == 0 else 'FALSE'}")


if __name__ == "__main__":
    {"run": run, "report": report}[sys.argv[1]]()
