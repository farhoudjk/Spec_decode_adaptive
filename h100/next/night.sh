#!/usr/bin/env bash
# The whole night without waiting for anybody (after test 3's setup):   bash h100/next/night.sh
# new engine, smoke test, short check; only if the check says GO: test 3, then test 3b. Every step posts by itself.
source "$(cd "$(dirname "$0")/.." && pwd)/env.sh"; set -uo pipefail; cd "$REPO"; B="bash h100/board.sh"; T="$HOME/cpu_gpu_test"; R="$HOME/results"; mkdir -p "$OUT"
note() { { echo "$1"; echo; echo '```'; tail -n "${3:-60}" "$2" | cut -c1-400; echo '```'; } | $B post; }
if [ ! -f "$OUT/GO" ]; then
  bash h100/test3/update_engine.sh > "$R/update.log" 2>&1 || { note "**Building the new engine failed.** Automatic post." "$R/update.log" 30; exit 1; }
  bash h100/queue.sh smoke || exit 1
  PRICES=$(python3 h100/prices.py "$T/test2") || exit 1; export PRICES
  if taskset -c "$(pick_cores 8)" python3 -u h100/test3/diag.py > "$R/check.log" 2>&1; then touch "$OUT/GO"; note "**The check says GO.** Test 3 starts now, then test 3b. Automatic post." "$R/check.log" 80
  else note "**The check says NO GO.** Nothing runs now, waiting for Feri. Automatic post." "$R/check.log" 80; exit 1; fi
fi
bash h100/queue.sh long && bash h100/next/queue.sh more
