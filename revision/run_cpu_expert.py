"""Missing experts on this pod's CPU: cpu_expert/bench.cpp at several thread counts and layouts, plus moving the activations.
python3 revision/run_cpu_expert.py <bench binary>  ->  results_revision/native/cpu_experts.json   (nothing else may run)"""
import json
import subprocess
import sys
import time

import numpy as np
import torch

runs = []
for threads, repack in ((7, 0), (7, 1), (6, 1), (8, 1), (4, 1), (6, 0)):
    p = subprocess.run([sys.argv[1], str(threads), str(repack), "64"], capture_output=True, text=True)
    if p.returncode:
        print(threads, repack, "failed", p.stderr[-300:])
        continue
    cells = json.loads(p.stdout)
    runs.append({"threads": threads, "repack": repack, "buffer": p.stderr.strip().splitlines()[-1], "cells": cells})
    print(threads, repack, p.stderr.strip().splitlines()[-1], "error against float", cells[0]["err"],
          {(c["x"], c["t"]): round(c["ms"], 2) for c in cells if c["t"] in (1, 4, 16)}, flush=True)
rows, y = [], []
for m in (1, 4, 16, 64, 128, 256, 512, 768):
    g = torch.randn(m, 2880, device="cuda", dtype=torch.bfloat16)
    c = torch.empty(m, 2880, dtype=torch.bfloat16, pin_memory=True)
    ms = []
    for _ in range(60):
        torch.cuda.synchronize()
        t = time.perf_counter()
        c.copy_(g, non_blocking=True); torch.cuda.synchronize()
        g.copy_(c, non_blocking=True); torch.cuda.synchronize()
        ms.append(1000 * (time.perf_counter() - t))
    rows.append([1, m]); y.append(float(np.median(ms[10:])))
w = np.linalg.lstsq(np.array(rows, float), np.array(y), rcond=None)[0]
json.dump({"runs": runs, "copy_ms": w.tolist(), "copy_measured": {r[1]: v for r, v in zip(rows, y)}}, open("results_revision/native/cpu_experts.json", "w"), indent=1)
print("activations to the CPU and back:", {r[1]: round(v, 3) for r, v in zip(rows, y)}, "fit", w)
