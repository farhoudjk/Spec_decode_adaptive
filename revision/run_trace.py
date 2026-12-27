"""Per-step traces under EAGLE3 speculative decoding.
python3 revision/run_trace.py            ->  results_revision/trace/<cell>.jsonl.<pid>"""
import argparse
import os

import server
from specloop_rt.workload import homogeneous
from sweep_sglang_depth_width import filter_overlong, run_open_loop

p = argparse.ArgumentParser()
p.add_argument("--shapes", nargs="+", default=["1:2", "3:2", "3:4", "4:8"], help="depth:width")
p.add_argument("--loads", nargs="+", default=["8:0.5", "16:1", "32:2"], help="batchcap:rate")
p.add_argument("--duration", type=float, default=90)
p.add_argument("--mem", default="0.965", help="--mem-fraction-static; bf16 target + draft leave about 3 GB on an A40")
a = p.parse_args()

draft = os.environ["GPTOSS_DRAFT_PATH"]
out = os.path.abspath("results_revision/trace")
os.makedirs(out, exist_ok=True)
port = 30942
for load in a.loads:
    B, rate = load.split(":")
    for shape in a.shapes:
        D, W = map(int, shape.split(":"))
        tag = f"D{D}_W{W}_B{B}_rate{rate}"
        if os.path.exists(f"{out}/{tag}.done"):
            continue
        for old in os.listdir(out):
            if old.startswith(tag + ".jsonl"):
                os.remove(os.path.join(out, old))
        proc = server.launch(port, f"{out}/server_{tag}.log", {"REV_TRACE_OUT": f"{out}/{tag}.jsonl"}, [
            "--speculative-algorithm", "EAGLE3", "--speculative-draft-model-path", draft,
            "--speculative-num-steps", str(D), "--speculative-eagle-topk", str(W),
            "--speculative-num-draft-tokens", str(min(16, D * W + 1)),
            "--max-running-requests", B, "--mem-fraction-static", a.mem, "--enable-return-routed-experts"])
        try:
            server.wait_for_server(port, proc, timeout_s=1800)
            trace = homogeneous(rtype="code", rate=float(rate), duration=a.duration, seed=0, use_real_corpus=True)
            trace = filter_overlong(trace, 2048, 128)
            server.send_one(port, trace[0].prompt, 8, request_timeout_s=300)
            run_open_loop(port, trace, 128, request_timeout_s=600)
            open(f"{out}/{tag}.done", "w").close()
            print("done", tag, flush=True)
        finally:
            server.stop_server(proc, port)
