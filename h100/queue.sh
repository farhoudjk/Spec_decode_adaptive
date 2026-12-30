#!/usr/bin/env bash
# Hani's queue. Every step saves and posts by itself, also after a failure.   bash h100/queue.sh tests | smoke | long
source "$(cd "$(dirname "$0")" && pwd)/env.sh"; set -uo pipefail; cd "$REPO"; B="bash h100/board.sh"; T="$HOME/cpu_gpu_test"
CPUS=$(pick_cores 8); N=$(echo "$CPUS" | tr ',' '\n' | grep -c .); echo "using $N real cores: $CPUS"
note() { { echo "$1"; echo; echo '```'; tail -n "${3:-70}" "$2"; echo '```'; } | $B post; }
quiet() { echo "$(date +%H:%M:%S) load before $1: $(cut -d' ' -f1-3 /proc/loadavg), GPU programs: $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -c .)" | tee -a "$HOME/results/load.txt"; }
case "${1:-}" in
  tests)
    for r in 1 2; do
      quiet "test 1 run $r"; taskset -c "$CPUS" bash l4/cpu_gpu_test.sh > "$HOME/results/t1_$r.log" 2>&1; e=$?
      [ $e = 0 ] || { note "**Test 1, run $r stopped (exit $e).** Automatic post." "$HOME/results/t1_$r.log" 40; exit 1; }
      cp "$T/result.txt" "$T/split_results.csv" "$HOME/results/"; $B save "test1_run$r" "$HOME/results/result.txt" "$HOME/results/split_results.csv" "$HOME/results/load.txt"
      note "**Test 1, run $r is complete**, $N real cores. Automatic post." "$T/result.txt"
    done
    quiet "test 2"; taskset -c "$CPUS" bash l4/test2/run.sh > "$HOME/results/t2.log" 2>&1; e=$?
    [ $e = 0 ] || { note "**Test 2 stopped (exit $e).** Automatic post." "$HOME/results/t2.log" 40; exit 1; }
    mkdir -p "$HOME/results/t2logs"; for d in "$T"/test2/run_*; do cp "$d/log.txt" "$HOME/results/t2logs/log_$(basename "$d").txt"; done
    $B save test2 "$T"/test2/{machine.txt,summary.txt} "$T"/test2/results_*.csv "$HOME"/results/t2logs/*.txt "$HOME/results/load.txt"
    note "**Test 2 is complete**, $N real cores. Automatic post." "$T/test2/summary.txt" ;;
  smoke|long)
    export THREADS="$N"; PRICES=$(python3 h100/prices.py "$T/test2") || { echo "no prices: test 2 must be finished first"; exit 1; }; export PRICES; echo "prices: $PRICES"
    if [ "$1" = smoke ]; then quiet smoke; taskset -c "$CPUS" python3 h100/test3/run.py smoke > "$HOME/results/smoke.log" 2>&1; e=$?; note "**Test 3, smoke test (exit $e)**, prices $PRICES. Automatic post." "$HOME/results/smoke.log"; exit $e; fi
    quiet "test 3"; taskset -c "$CPUS" python3 h100/test3/run.py tune > "$HOME/results/tune.log" 2>&1 && taskset -c "$CPUS" python3 h100/test3/run.py full > "$HOME/results/full.log" 2>&1; e=$?
    for f in tune full; do [ ! -f "$OUT/raw.$f.jsonl" ] || gzip -kf "$OUT/raw.$f.jsonl"; done
    L=(); for f in "$OUT"/chosen.json "$OUT"/raw.tune.jsonl.gz "$OUT"/raw.full.jsonl.gz "$HOME"/results/{tune,full,smoke}.log "$HOME/results/load.txt"; do [ ! -f "$f" ] || L+=("$f"); done; $B save test3 "${L[@]}"
    note "**Test 3 ended (exit $e)**, prices $PRICES. Automatic post." "$HOME/results/$([ -f "$HOME/results/full.log" ] && echo full || echo tune).log" 45 ;;
  *) sed -n 2p "$0" ;;
esac
