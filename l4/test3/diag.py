"""Not a test, nothing here counts: where does the time of a step go when CPU and GPU share the experts?
python3 diag.py        needs the engine with the timing switch (update_engine.sh), LLAMA_SERVER, GGUF as in run.py; about 15 minutes. It checks the fix
(copies of the expert biases on the GPU) and ends with GO (exit code 0) or NO GO (exit code 1)."""
import json
import os
import re
import statistics

import run as t

os.environ["GGML_SCHED_TIMES"] = "1"
OUT = t.OUT + "/diag"
CPUS = len(os.sched_getaffinity(0))
ALL, SPARE, HALF = str(CPUS), str(max(1, CPUS - 2)), str(max(1, CPUS // 2))
E, T, U = (getattr(t, k, v) for k, v in (("E", .12), ("T", 1.0), ("U", 1.136)))   # prices, as in run.py
price = lambda m: f"{E:.4f},{T * m:.4f},{U:.4f}"
PLAN = [("balanced", price(1), ALL, 16, "old: biases stay in RAM"), ("balanced", price(1), ALL, 16, ""), ("balanced", price(1.5), ALL, 16, ""), ("cache", None, ALL, 16, ""), ("share", "0.3", ALL, 16, ""),
        ("cache", None, ALL, 4, ""), ("balanced", price(1), ALL, 4, ""), ("cache", None, ALL, 1, ""), ("balanced", price(1), ALL, 1, "")]


def main():
    os.makedirs(OUT, exist_ok=True)
    _command = t.command
    print(f"{CPUS} CPUs, 3 drafts, chat prompts of part tune, 64 tokens. ms per layer are means over the layers with a cache.")
    got, text0 = {}, None
    for k, (way, value, th, n, extra) in enumerate(PLAN):
        def command(*a):
            cmd, env = _command(*a)
            return cmd, env | ({"LLAMA_MOE_CACHE_BIAS": "0"} if extra else {})
        t.command = command
        log = f"{OUT}/server_{k}.log"
        print(f"\n[{k}] {way}, {th} threads, {n} request(s), price {value} {extra}", flush=True)
        try:
            rows = t.server_run(way, 4, value, th, "tune", [("chat", n, 1)], 64, f"{OUT}/raw.jsonl", log)
        except Exception as e:
            print("   FAILED:", e)
            continue
        steps = [b - a for r in rows for x in r["times"] for a, b in zip(sorted(set(x)), sorted(set(x))[1:])]
        print(f"   median time between steps {1000 * statistics.median(steps):.0f} ms, accepted {rows[0]['accepted']} of {rows[0]['drafted']}")
        text = open(log, errors="replace").read()
        for l in re.findall(r"(sched_times:.*|balance:.*|\d+ expert biases copied.*)", text):
            print("   " + l)
        if k == 0:
            text0 = rows[0]["out"]
        elif n == 16 and text0:
            print(f"   first 16 tokens equal to run 0: {sum(a[:16] == b[:16] for a, b in zip(rows[0]['out'], text0))}/16")
        x = re.findall(r"cpu_in ([\d.]+), cpu ([\d.]+), gpu_after", text)
        got[k] = (1000 * statistics.median(steps), *(map(float, x[-1]) if x else (-1, -1)))
    ok = 0 in got and 1 in got and got[1][2] > 1 and got[1][1] < got[1][2] / 2 and got[1][0] < .95 * got[0][0]
    print("\nDIAG FINISHED:", "GO, the CPU part now runs while the GPU works, and the step is faster" if ok else "NO GO, wait for Feri")
    raise SystemExit(0 if ok else 1)


main()
