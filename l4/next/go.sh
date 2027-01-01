#!/usr/bin/env bash
# Tests 3b, 4 and 6, after test 3:   bash l4/next/go.sh        Start it at any time: it waits until test 3 is complete. It continues where it stopped.
set -uo pipefail
cd "$(dirname "$0")/../.."; B="bash l4/board.sh"; T="$HOME/cpu_gpu_test"; export LLAMA_SERVER="$T/engine3/build/bin/llama-server" GGUF="$T/gguf" OUT="${OUT:-$T/test3}"
for d in /usr/local/cuda/lib64 "$HOME/cuda/lib64"; do [ -d "$d" ] && export LD_LIBRARY_PATH="$d:${LD_LIBRARY_PATH:-}"; done
[ -f "$T/venv3/bin/activate" ] && . "$T/venv3/bin/activate"
complete() { grep -q "^R4" "$T/full.txt" 2>/dev/null && ! tail -3 "$T/full.txt" | grep -q "NOT FINAL" && ! pgrep -f "[l]4/test3/run.py" > /dev/null; }
until complete; do sleep "${WAIT:-120}"; done; sleep "${WAIT:-120}"
note() { { echo "$1"; echo; echo '```'; tail -n "${3:-40}" "$2" | cut -c1-300; echo '```'; } | $B post; }
run() { python3 -u l4/next/run.py "$1" full > "$T/$1.txt" 2>&1; local e=$?      # a crash: once more, finished runs are kept
  [ $e = 0 ] || { sleep "${WAIT:-60}"; python3 -u l4/next/run.py "$1" full >> "$T/$1.txt" 2>&1; e=$?; }; gzip -kf "$OUT/$1/raw.full.jsonl"
  local L=("$OUT/$1/raw.full.jsonl.gz" "$OUT/$1/chosen.json" "$T/$1.txt"); [ ! -f "$OUT/$1/raw.tune.jsonl" ] || { gzip -kf "$OUT/$1/raw.tune.jsonl"; L+=("$OUT/$1/raw.tune.jsonl.gz"); }
  $B save "$1" "${L[@]}"; note "**$1 ended (exit $e).** Automatic post." "$T/$1.txt"; return $e; }
qwen() (      # setup, smoke test, and the test only if the smoke test looks right (as on the H100 slice)
  export PRICES=0.0620,0.1184,0.2340      # from test 2 on this machine
  bash l4/next/setup_qwen.sh > "$T/setup_qwen.txt" 2>&1 || { note "**Qwen setup failed**, going on with the other tests. Automatic post." "$T/setup_qwen.txt" 20; exit 1; }
  python3 -u l4/next/run.py qwen smoke > "$T/qwen_smoke.txt" 2>&1 && python3 - "$T/qwen_smoke.txt" <<'PY' || { note "**Qwen: the smoke test does not look right**, the test waits for Feri, the other tests go on. Automatic post." "$T/qwen_smoke.txt" 30; exit 1; }
import re, sys
t = open(sys.argv[1]).read()
x = [int(a) / int(b) for a, b in re.findall(r"size \d: (\d+)/(\d+)", t)]
sys.exit(not ("SMOKE FINISHED" in t and len(x) == 12 and min(x) >= .5))
PY
  note "**Qwen: the smoke test looks right**, the test starts. Automatic post." "$T/qwen_smoke.txt" 16
  python3 -u l4/next/run.py qwen tune > "$T/qwen_tune.txt" 2>&1 || { note "**Qwen: tuning failed.** Automatic post." "$T/qwen_tune.txt" 30; exit 1; }
  run qwen )
half() (      # one of the two cores (its two threads); the CPU's prices of 20b (0.12, 1.0) are doubled, then tuned
  export PRICES=0.24,2.0,1.136; C=$(cat /sys/devices/system/cpu/cpu0/topology/thread_siblings_list)
  taskset -c "$C" python3 -u l4/next/run.py 20b_3cpu tune > "$T/20b_3cpu_tune.txt" 2>&1 || { note "**20b_3cpu: tuning failed.** Automatic post." "$T/20b_3cpu_tune.txt" 30; exit 1; }
  python3() { command taskset -c "$C" python3 "$@"; }; run 20b_3cpu )
for s in 20b_curve 20b_drafts 20b_big; do run $s; done
qwen
for s in 20b_6 20b_cache2 20b_cache4 20b_12; do run $s; done
half
for s in 20b_18 20b_24; do run $s; done
echo "QUEUE EMPTY" | $B post
