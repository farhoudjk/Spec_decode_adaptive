"""Full tree traces. python3 revision/run_tree.py --preset gptoss -> results_revision/tree_<preset>/<cell>.pkl.<pid>
Cells: pool (largest tree, used for replay), calib (other tree sizes, step-time fit), table (disjoint prompts,
used only to build the token-id -> experts table). No prompt is used twice inside a cell."""
import argparse
import hashlib
import os
import random
import types

import server
from presets import PRESETS
from specloop_rt.real_corpus import build_corpus
from sweep_sglang_depth_width import run_open_loop

p = argparse.ArgumentParser()
p.add_argument("--preset", default="gptoss", choices=PRESETS)
p.add_argument("--cells", nargs="+", default=[
    "pool:4:8:32:0.5:90", "pool:4:8:32:1:90", "pool:4:8:32:2:90", "table:4:8:16:2:90",
    "calib:1:2:3:0.5:45", "calib:1:2:3:2:45", "calib:3:4:13:0.5:45", "calib:3:4:13:2:45"],
    help="kind:depth:width:tree tokens:rate:seconds")
p.add_argument("--cap", default="16", help="max running requests")
p.add_argument("--out", default=None)
p.add_argument("--no-experts", action="store_true", help="do not return expert IDs; also time prefill steps")
p.add_argument("--new-tokens", type=int, default=160)
a = p.parse_args()
P = PRESETS[a.preset]
out = os.path.abspath(a.out or f"results_revision/tree_{a.preset}")
os.makedirs(out, exist_ok=True)


def prompts(split):
    """Mixed code / QA / chat prompts in the model's chat format. split 0 = table, 1 = pool and calib."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(P["model"])
    seen, kept = set(), []
    for rtype in ("code", "rag", "chat"):
        for text in build_corpus(rtype, 164 if rtype == "code" else 600, seed=0):
            h = int(hashlib.sha1(text.encode()).hexdigest(), 16)
            if h in seen or h % 2 != split or len(text) > 4000:
                continue
            seen.add(h)
            kept.append(tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False,
                                                add_generation_prompt=True))
    random.Random(split).shuffle(kept)
    return kept


cache = {}
for cell in a.cells:
    kind, D, W, N, rate, seconds = cell.split(":")
    tag = f"{kind}_D{D}_W{W}_N{N}_rate{rate}"
    if os.path.exists(f"{out}/{tag}.done"):
        continue
    for old in os.listdir(out):
        if old.startswith(tag + ".pkl"):
            os.remove(os.path.join(out, old))
    split = 0 if kind == "table" else 1
    pool = cache.setdefault(split, prompts(split))
    rng, t, reqs = random.Random(f"{kind}{rate}"), 0.0, []
    order = rng.sample(range(len(pool)), len(pool))
    while True:
        t += rng.expovariate(float(rate))
        if t > float(seconds) or len(reqs) == len(order):
            break
        reqs.append(types.SimpleNamespace(prompt=pool[order[len(reqs)]], arrival_s=t, max_tokens=a.new_tokens))
    port = 30943
    proc = server.launch(port, f"{out}/server_{tag}.log", {"REV_TREE_OUT": f"{out}/{tag}.pkl", **({"REV_TREE_PREFILL": "1"} if a.no_experts else {})}, [
        *P["args"], "--speculative-algorithm", "EAGLE3", "--speculative-draft-model-path", P["draft"],
        "--speculative-num-steps", D, "--speculative-eagle-topk", W, "--speculative-num-draft-tokens", N,
        "--max-running-requests", a.cap, "--mem-fraction-static", P["mem"], *([] if a.no_experts else ["--enable-return-routed-experts"])],
        model=P["model"])
    try:
        server.wait_for_server(port, proc, timeout_s=1800)
        server.send_one(port, "Hello", 8, request_timeout_s=300)
        rows = run_open_loop(port, reqs, a.new_tokens, request_timeout_s=900)
        server.send_one(port, "Hello", 8, request_timeout_s=300)  # flushes the last pending records
        open(f"{out}/{tag}.done", "w").close()
        print("done", tag, len(rows), "requests", flush=True)
    finally:
        server.stop_server(proc, port)
