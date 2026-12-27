"""python3 revision/run_merge.py [--report]  ->  results_revision/merge/
1 writes the tokens-only tuned kernel table as an SGLang tuning file (used by every pass from now on)
2 times verify alone, prefill alone and both merged at n running requests (hooks/rev_merge.py)"""
import glob
import json
import os
import sys
import threading
import time

import numpy as np
import requests

import server
from presets import PRESETS

HERE = os.path.dirname(os.path.abspath(__file__))
out = os.path.abspath("results_revision/merge")
CONFIGS = os.path.join(HERE, "kernel_configs")
ROUNDS = 4  # different real steps per request count; their expert counts differ a lot
TREE = ("4", "8", "8")  # depth, width, verified tokens per request: best fixed tree size in the tuned replay


def write_kernel_table():
    import triton
    from run_tune import choose
    sel, _ = choose(json.load(open("results_revision/kernel_tune.json")))
    names = ("BLOCK_SIZE_M", "BLOCK_SIZE_N", "BLOCK_SIZE_K", "GROUP_SIZE_M", "num_warps")
    folder = f"{CONFIGS}/configs/triton_{triton.__version__.replace('.', '_')}"
    os.makedirs(folder, exist_ok=True)
    default = lambda m: (16, 32, 64, 1, 4) if m <= 32 else (64, 64, 32, 8, 4)
    json.dump({str(m): dict(zip(names, q or default(m))) for m, q in sel["tokens"].items()},
              open(f"{folder}/E=32,N=2880,device_name=NVIDIA_A40.json", "w"), indent=1)


def texts():
    from specloop_rt.real_corpus import build_corpus
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(PRESETS["gptoss"]["model"])
    kinds = {k: build_corpus(k, 100, seed=1) for k in ("code", "rag", "chat")}
    chat = lambda t: tok.apply_chat_template([{"role": "user", "content": t}], tokenize=False, add_generation_prompt=True)
    ids = [tok("\n\n".join(kinds[k][:60]), add_special_tokens=False)["input_ids"][:1280] for k in kinds]
    np.savez(f"{out}/prompts.npz", ids=np.array(ids))
    pool = [chat(t) for i in range(12) for t in (kinds["code"][60 + i], kinds["rag"][60 + i], kinds["chat"][60 + i])]
    return [t for t in pool if len(tok(t)["input_ids"]) < 1000]


def collect(sizes):
    os.makedirs(out, exist_ok=True)
    write_kernel_table()
    pool, P, base = texts(), PRESETS["gptoss"], f"{out}/raw"
    for f in glob.glob(f"{base}.*") + glob.glob(f"{out}/merge.json"):
        os.remove(f)
    port, (D, W, N) = 30945, TREE
    proc = server.launch(port, f"{out}/server.log", {"REV_MERGE_OUT": base, "REV_MERGE_PROMPTS": f"{out}/prompts.npz",
                                                     "SGLANG_MOE_CONFIG_DIR": CONFIGS}, [
        "--speculative-algorithm", "EAGLE3", "--speculative-draft-model-path", P["draft"], "--speculative-num-steps", D,
        "--speculative-eagle-topk", W, "--speculative-num-draft-tokens", N, "--max-running-requests", "18",
        "--mem-fraction-static", os.environ.get("MERGE_MEM", "0.965"), "--disable-radix-cache", "--watchdog-timeout", "7200",
        "--skip-server-warmup", "--cuda-graph-backend-decode", "disabled", "--cuda-graph-backend-prefill", "disabled"])
    try:
        server.wait_for_server(port, proc, timeout_s=1800)
        for n in sizes:
            def ask(i):
                try:
                    requests.post(f"http://127.0.0.1:{port}/generate", timeout=600, json={
                        "text": pool[i], "sampling_params": {"temperature": 0, "max_new_tokens": 900, "ignore_eos": True}})
                except requests.RequestException:
                    pass
            threads = [threading.Thread(target=ask, args=(i,), daemon=True) for i in range(n)]
            [t.start() for t in threads]
            t0 = time.time()
            for k in range(ROUNDS):
                time.sleep(3 if k == 0 else 1.5)  # lets the server move on to new text
                with open(f"{base}.tmp", "w") as f:
                    f.write(f"{n} {k}")
                os.replace(f"{base}.tmp", f"{base}.trigger")
                while not os.path.exists(f"{base}.n{n}.{k}.json"):
                    if proc.poll() is not None or time.time() - t0 > 400:
                        raise RuntimeError(f"n={n} round {k}: no result")
                    time.sleep(0.2)
            print(f"n={n} done in {time.time() - t0:.0f} s", flush=True)
            requests.post(f"http://127.0.0.1:{port}/abort_request", json={"abort_all": True}, timeout=30)
            [t.join(60) for t in threads]
    finally:
        server.stop_server(proc, port)
    json.dump([json.load(open(f"{base}.n{n}.{k}.json")) for n in sizes for k in range(ROUNDS)], open(f"{out}/merge.json", "w"))


def report():
    raw = [r for d in json.load(open(f"{out}/merge.json")) for r in d["rows"]]
    med = lambda r, k: float(np.median(r["ms"][k]))
    groups = {}
    for r in raw:
        groups.setdefault((r["n"], r["prompt"], r["prefix"]), []).append(r)
    print(f"gpt-oss-20b, A40, tuned kernels, {raw[0]['tree']} verified tokens per request, eager passes. Each cell: mean over {ROUNDS} different real "
          f"steps (1 for prefix 256) of the median of {len(raw[0]['ms']['verify'])} runs")
    print("  n prompt prefix |  verify prefill  merged | saved vs separate  added to verify | experts/layer: verify prefill merged | same verified tokens")
    for (n, P, L), g in groups.items():
        m = lambda f: float(np.mean([f(r) for r in g]))
        v, p, c = (m(lambda r: med(r, k)) for k in ("verify", "prefill", "merged"))
        print(f"{n:3d} {P:6d} {L:6d} | {v:7.1f} {p:7.1f} {c:7.1f} | {v + p - c:6.1f} ms {100 * (1 - c / (v + p)):5.1f}%  {c - v:12.1f} ms |"
              f" {m(lambda r: r['E_verify']):21.1f} {m(lambda r: r['E_prefill']):7.1f} {m(lambda r: r['E_merged']):6.1f} | {100 * m(lambda r: r['check_verify'][0]):.1f}%")
    print("\nverify ms of each real step:", {n: [round(med(r, "verify"), 1) for r in raw if r["n"] == n and r["prompt"] == 16] for n in sorted({r["n"] for r in raw})})
    checks = [(r["n"], r["prompt"], c) for r in raw for c in r["prompt_checks"]]
    bad = [x for x in checks if not x[2][0]]
    print(f"next prompt token differs in {len(bad)} of {len(checks)} checks; gap between the two best logits there: "
          f"{[round(x[2][1], 2) for x in bad]}, largest logit change {[round(x[2][2], 2) for x in bad]}")
    print("\nLayered Prefill, 2 layer groups: measured step ms per group against verify + (merged - verify) / 2")
    for r in raw:
        if "layers0-12" in r["ms"]:
            v, c = med(r, "verify"), med(r, "merged")
            print(f"{r['n']:3d} {r['prompt']:6d}  first half {med(r, 'layers0-12'):6.1f}  second half {med(r, 'layers12-24'):6.1f}  rule {v + (c - v) / 2:6.1f}")


if __name__ == "__main__":
    if "--report" not in sys.argv:
        collect([int(x) for x in os.environ.get("MERGE_N", "1 2 4 8 12 16").split()])
    report()
