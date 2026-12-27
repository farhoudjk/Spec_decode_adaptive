"""Do CUDA graphs remove the CPU floor of small passes? python3 revision/run_graph.py -> results_revision/offload/graph.json
4 requests. (b): one token per request, 8 experts. (c): trees of 8 tokens, 8 experts. (a): trees of 8 tokens, all experts.
Rule, fixed before the run: the floor is gone if the pass with graphs on takes at most 10% longer than its GPU work alone.
Changed after two failed tries: the GPU-only time is the one from the timing passes of run_fixed.py (same request count,
tokens and expert limit, 4 real batches). In the full server path the CPU waits for the GPU, so it cannot be measured there."""
import json
import os
import sys

import numpy as np

import run_cheap as C
import run_fixed as F
import server
from presets import PRESETS

out = os.path.abspath("results_revision/offload")
C.out, raw = out, f"{out}/raw.graph"
EAGLE = ["--speculative-algorithm", "EAGLE3", "--speculative-draft-model-path", PRESETS["gptoss"]["draft"],
         "--speculative-num-steps", "4", "--speculative-eagle-topk", "8", "--speculative-num-draft-tokens", "8"]


def run(name, graphs, args, limits, ids):
    path = f"{raw}_{name}_{'on' if graphs else 'off'}"
    if not (os.path.exists(path) and "--keep" in sys.argv):
        measure(name, graphs, args, limits, ids, path)
    rows = [json.loads(l) for l in open(path)]
    res = {}
    for M in limits:
        for queued in (0,):
            x = [r for r in rows if r["M"] == M and r["queued"] == queued and r["n"] == 4 and r["graph"] == graphs]
            assert len(x) >= 10, (name, graphs, M, queued, len(x), rows[-3:])
            res[M, queued] = (float(np.median([r["ms"] for r in x])), len(x))
    return res


def measure(name, graphs, args, limits, ids, path):
    for f in (path, path + ".ctl"):
        if os.path.exists(f):
            os.remove(f)
    proc = server.launch(C.PORT, f"{out}/server_graph_{name}_{graphs}.log", {"SGLANG_MOE_CONFIG_DIR": C.CONFIGS, "REV_GRAPH": path}, [
        "--mem-fraction-static", "0.965", "--max-running-requests", "16", "--disable-radix-cache", "--skip-server-warmup", *args,
        *([] if graphs else ["--cuda-graph-backend-decode", "disabled", "--cuda-graph-backend-prefill", "disabled"])])
    try:
        server.wait_for_server(C.PORT, proc, timeout_s=1800)
        for rep in range(2):
            for M in limits:
                for queued in (0,):
                    with open(path + ".ctl", "w") as f:
                        f.write(f"{M} {queued}")
                    C.post(ids, 40 if name == "plain" else 64)
    finally:
        server.stop_server(proc, C.PORT)


if __name__ == "__main__":
    ids = F.batches()[4, "tune0"]
    got = {(name, g): run(name, g, args, limits, ids) for name, args, limits in (("plain", [], (8,)), ("tree", EAGLE, (8, 0))) for g in (True, False)}
    lines, gone = [], []
    import sim_offload as S
    S.prepare()
    for label, name, M, key in (("(b) one token, 8 experts", "plain", 8, ("one", 4, 1, 8)), ("(c) tree of 8, 8 experts", "tree", 8, ("verify", 4, 8, 8)),
                                ("(a) tree of 8, all experts", "tree", 0, ("verify", 4, 8, 0))):
        gpu = float(S.G["part"][key][:2].sum())
        on, off = got[name, True], got[name, False]
        gone.append(on[M, 0][0] <= 1.10 * gpu)
        lines.append(f"{label}: graphs off {off[M, 0][0]:.1f} ms, graphs on {on[M, 0][0]:.1f} ms, GPU work alone {gpu:.1f} ms")
        print(lines[-1], "-> floor", "gone" if gone[-1] else "still there", flush=True)
    json.dump({"lines": lines, "gone": gone, "floor_gone_for_all": all(gone)}, open(f"{out}/graph.json", "w"), indent=1)
