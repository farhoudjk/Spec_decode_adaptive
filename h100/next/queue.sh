#!/usr/bin/env bash
# After test 3. Every step saves and posts by itself, also after a failure.   bash h100/next/queue.sh more | qwen_auto | qwen_smoke | qwen | 120b_smoke | 120b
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
    run() { quiet "$1"; go "$1" full; local e=$?; save "$1"; note "**$1 ended (exit $e).** Automatic post." "$R/$1_full.log" 40; [ $e = 0 ] || bad=1; }
    for s in 20b_curve 20b_drafts 20b_big 20b_6 20b_24 20b_18 20b_12; do run $s; done
    bash h100/next/queue.sh qwen_auto || bad=1
    for s in 20b_cache2 20b_cache4; do run $s; done
    CPUS=$(echo "$CPUS" | cut -d, -f1-3); export THREADS=3 PRICES=$(echo "$PRICES" | awk -F, '{printf "%.4f,%.4f,%s", 2 * $1, 2 * $2, $3}')      # half of the CPUs: the CPU's prices are doubled, then tuned
    go 20b_3cpu tune && run 20b_3cpu || { bad=1; note "**20b_3cpu: tuning failed.** Automatic post." "$R/20b_3cpu_tune.log" 30; }
    exit $bad ;;
  qwen_auto)      # setup, smoke test, and test 4 only if the smoke test looks right
    bash h100/next/setup_qwen.sh > "$R/setup_qwen.log" 2>&1 || { note "**Qwen setup failed**, going on with the other tests. Automatic post." "$R/setup_qwen.log" 20; exit 1; }
    bash h100/next/queue.sh qwen_smoke; e=$?
    if [ $e = 0 ] && python3 - "$R/qwen_smoke.log" <<'PY'
import re, sys
t = open(sys.argv[1]).read()
x = [int(a) / int(b) for a, b in re.findall(r"size \d: (\d+)/(\d+)", t)]
print("lowest share of equal first tokens:", min(x, default=0))
sys.exit(not ("SMOKE FINISHED" in t and len(x) == 12 and min(x) >= .5))
PY
    then exec bash h100/next/queue.sh qwen; else note "**Qwen: the smoke test does not look right**, test 4 waits for Feri, the other tests go on. Automatic post." "$R/qwen_smoke.log" 30; exit 1; fi ;;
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
