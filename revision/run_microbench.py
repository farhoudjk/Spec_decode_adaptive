"""python3 revision/run_microbench.py   ->  results_revision/microbench.json"""
import os
import sys

import server

out = os.path.abspath("results_revision")
os.makedirs(out, exist_ok=True)
result, trigger = f"{out}/microbench.json", f"{out}/bench.trigger"
for path in (result, trigger):
    if os.path.exists(path):
        os.remove(path)
port = 30941
proc = server.launch(port, f"{out}/server_microbench.log",
                     {"REV_BENCH_OUT": result, "REV_BENCH_TRIGGER": trigger},
                     ["--cuda-graph-backend-decode", "disabled", "--cuda-graph-backend-prefill", "disabled"])
try:
    server.wait_for_server(port, proc, timeout_s=1800)
    open(trigger, "w").close()
    server.send_one(port, "Write a short function that adds two numbers.", 8, request_timeout_s=900)
finally:
    server.stop_server(proc, port)
if not os.path.exists(result):
    sys.exit(f"FAILED: no result, see {out}/server_microbench.log (look for '[rev] patched')")
print("wrote", result)
