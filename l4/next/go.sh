#!/usr/bin/env bash
# Tests 3c and 3b, after test 3:   bash l4/next/go.sh        Start it at any time: it waits until test 3 is complete. It continues where it stopped.
set -uo pipefail
cd "$(dirname "$0")/../.."; B="bash l4/board.sh"; T="$HOME/cpu_gpu_test"; export LLAMA_SERVER="$T/engine3/build/bin/llama-server" GGUF="$T/gguf" OUT="${OUT:-$T/test3}"
for d in /usr/local/cuda/lib64 "$HOME/cuda/lib64"; do [ -d "$d" ] && export LD_LIBRARY_PATH="$d:${LD_LIBRARY_PATH:-}"; done
[ -f "$T/venv3/bin/activate" ] && . "$T/venv3/bin/activate"
complete() { grep -q "^R4" "$T/full.txt" 2>/dev/null && ! tail -3 "$T/full.txt" | grep -q "NOT FINAL" && ! pgrep -f "[l]4/test3/run.py" > /dev/null; }
until complete; do sleep "${WAIT:-120}"; done; sleep "${WAIT:-120}"
for s in 20b_32users 20b_24 20b_6 20b_18 20b_12 20b_curve 20b_drafts 20b_big; do
  python3 -u l4/next/run.py $s full > "$T/$s.txt" 2>&1; e=$?; gzip -kf "$OUT/$s/raw.full.jsonl"
  $B save "$s" "$OUT/$s/raw.full.jsonl.gz" "$OUT/$s/chosen.json" "$T/$s.txt"
  { echo "**$s ended (exit $e).** Automatic post."; echo; echo '```'; tail -n 40 "$T/$s.txt" | cut -c1-300; echo '```'; } | $B post
done
echo "QUEUE EMPTY" | $B post
