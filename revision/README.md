# Phase 0 (gpt-oss-20b, one A40)

Put this `revision/` folder in the repo root. Run everything from the repo root.

    bash revision/setup_a40.sh          # once
    source /workspace/env.sh
    python3 revision/run_microbench.py  # minutes: does expert count change layer time?
    python3 revision/run_trace.py       # 12 cells: per-step tokens, experts, GPU time
    python3 revision/analyze.py         # prints G1 and G2

Stop after the microbenchmark and check G1 (`python3 revision/analyze.py`) before the long runs.
Send back the whole `results_revision/` folder.

Notes
- Written against SGLang 0.5.17 source. Not yet run on a GPU: expect to fix something on first launch.
  If there is no result, look for `[rev] patched` in the server log.
- Traces need `--enable-return-routed-experts`, which adds some overhead to each step.
- gpu_ms covers the GPU stream of one forward, not CPU scheduling time.
- G1 uses the read bandwidth measured on the same GPU and the expert size actually resident in memory.
- `--moe-runner-backend triton` holds bf16 experts (49.8 MB each), not MXFP4. `triton_kernel` would keep 4-bit.
