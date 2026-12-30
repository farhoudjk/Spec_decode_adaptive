#!/usr/bin/env bash
# After test 3. Every step saves and posts by itself, also after a failure.   bash h100/next/queue.sh more | qwen_smoke | qwen | 120b_smoke | 120b
source "$(cd "$(dirname "$0")/.." && pwd)/env.sh"; set -uo pipefail; cd "$REPO"; B="bash h100/board.sh"; T="$HOME/cpu_gpu_test"; R="$HOME/results"
CPUS=$(pick_cores 8); export THREADS=$(echo "$CPUS" | tr ',' '\n' | grep -c .)
note() { { echo "$1"; echo; echo '```'; tail -n "${3:-60}" "$2"; echo '```'; } | $B post; }
quiet() { echo "$(date +%H:%M:%S) load before $1: $(cut -d' ' -f1-3 /proc/loadavg), GPU programs: $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -c .)" | tee -a "$R/load.txt"; }
go() { taskset -c "$CPUS" python3 h100/next/run.py "$1" "$2" > "$R/$1_$2.log" 2>&1; }
save() { local L=() f; for f in tune full; do [ ! -f "$OUT/$1/raw.$f.jsonl" ] || gzip -kf "$OUT/$1/raw.$f.jsonl"; done
  for f in "$OUT/$1"/chosen.json "$OUT/$1"/raw.{tune,full}.jsonl.gz "$R/$1"_{smoke,tune,full}.log "$R/load.txt"; do [ ! -f "$f" ] || L+=("$f"); done; $B save "$1" "${L[@]}"; }
case "${1:-}" in
  more)
    [ -f "$OUT/chosen.json" ] && grep -q "^R4" "$R/full.log" && ! tail -3 "$R/full.log" | grep -q "NOT FINAL" || { echo "test 3 must be finished first"; exit 1; }
    PRICES=$(python3 h100/prices.py "$T/test2") || exit 1; export PRICES; bad=0
    for s in 20b_32users 20b_24 20b_6 20b_18 20b_12; do quiet "$s"; go $s full; e=$?; save $s; note "**Test 3b, $s ended (exit $e).** Automatic post." "$R/${s}_full.log" 40; [ $e = 0 ] || bad=1; done; exit $bad ;;
  qwen_smoke|qwen)
    PRICES=$(python3 h100/next/prices_qwen.py "$T/test2") || { echo "no Qwen prices: test 2 must be finished first"; exit 1; }; export PRICES; echo "prices: $PRICES"
    if [ "$1" = qwen_smoke ]; then quiet "$1"; go qwen smoke; e=$?; note "**Test 4 (Qwen), smoke test (exit $e)**, prices $PRICES. Automatic post." "$R/qwen_smoke.log"; exit $e; fi
    quiet "test 4"; go qwen tune && go qwen full; e=$?; save qwen
    note "**Test 4 (Qwen) ended (exit $e)**, prices $PRICES. Automatic post." "$R/qwen_$([ -f "$R/qwen_full.log" ] && echo full || echo tune).log" ;;
  120b_smoke|120b)
    [ -f "$OUT/chosen.json" ] || { echo "test 3 must be finished first"; exit 1; }
    if [ "$1" = 120b_smoke ]; then quiet "$1"; go 120b smoke; e=$?; note "**Test 5 (gpt-oss-120b), smoke test (exit $e).** Automatic post." "$R/120b_smoke.log"; exit $e; fi
    quiet "test 5"; go 120b full; e=$?; save 120b
    note "**Test 5 (gpt-oss-120b) ended (exit $e).** Automatic post." "$R/120b_full.log" ;;
  *) sed -n 2p "$0" ;;
esac
