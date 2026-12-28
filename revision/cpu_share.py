"""How much of a step is CPU expert time? gpt-oss-120b, op-offload OFF. Information only, no pass mark. python3 revision/cpu_share.py run | report
Method, fixed before the run: repeat step 1 (same prompts, seeds, server) with the experts of 18 instead of 12 layers on the CPU.
(step time at 18 - step time at 12) / 6 = extra time of one layer on the CPU; times 12 = CPU expert time in the step 1 setup.
It is slightly too low, because the time the GPU would need for the same layer is subtracted. No speculation and size 2, 3 seeds."""
import json
import sys

import numpy as np

import run_cpu_server as R

BASE = "results_revision/cpu_server"

if sys.argv[1] == "run":
    R.NCMOE, R.OUT, R.SIZES = 18, BASE + "/ncmoe18", (0, 2)
    R.run()
else:
    load = lambda p: [json.loads(l) for l in open(p + "/raw.runs.jsonl")]
    a, b = load(BASE), load(BASE + "/ncmoe18")

    def step(rows, n, z, s):
        """ms per step: time / (tokens per request / tokens per step)"""
        x = [r for r in rows if (r["n"], r["size"], r["seed"]) == (n, z, s)]
        t = [q for r in x for q in r["timings"]]
        per = 1 + (sum(q["draft_n_accepted"] for q in t) / sum(q["draft_n"] for q in t) * (z - 1) if z else 0)
        return 1000 * sum(r["decode_s"] for r in x) / (sum(r["decode_tokens"] for r in x) / n) * per

    print("CPU EXPERT TIME, gpt-oss-120b, op-offload OFF, 12 of 36 layers on the CPU; from runs with 12 and 18 CPU layers, 3 seeds")
    print("requests setting | ms per step, 12 layers  18 layers | CPU expert ms at 12 layers [each seed] | share of the step")
    for n in R.REQS:
        for z in (0, 2):
            p, q = [[step(rows, n, z, s) for s in R.SEEDS] for rows in (a, b)]
            c = [2 * (y - x) for x, y in zip(p, q)]
            print(f"{n:8d} size {z}  | {np.mean(p):20.1f} {np.mean(q):10.1f} | {np.mean(c):8.1f}  [{', '.join(f'{x:.1f}' for x in c)}] | {100 * np.mean(c) / np.mean(p):.0f}%" + ("  NOT VALID" if n == 16 else ""))
    print("16 requests: not valid. The method assumes that every CPU layer costs the same, and there it gives an impossible 139%.\n"
          "1 and 4 requests: rough only, the seeds differ a lot.")
