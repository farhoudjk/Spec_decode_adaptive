#!/usr/bin/env bash
# Puts the newest engine.patch into engine3 and rebuilds the server (a few minutes). The new part only measures time, and only with GGML_SCHED_TIMES=1.
set -euo pipefail
SRC="$(cd "$(dirname "$0")" && pwd)"; cd "$HOME/cpu_gpu_test"; export PATH="$HOME/cuda/bin:/usr/local/cuda/bin:$PATH"
git -C engine3 checkout -q -- . ; git -C engine3 apply "$SRC/engine.patch"; git -C engine3 diff --stat
cmake --build engine3/build --target llama-server -j "$(nproc)" >> engine3.log 2>&1 || { grep -iE "error" engine3.log | tail -20; echo "STOP: building failed"; exit 1; }
echo "ENGINE UPDATED"
