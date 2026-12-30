#!/usr/bin/env bash
# Test 3 from here on, without waiting for anybody:   bash l4/test3/go.sh
# new engine, short check, and only if the check says GO: tune and full. Every step posts by itself. It continues where it stopped if started again.
set -uo pipefail
cd "$(dirname "$0")/../.."; B="bash l4/board.sh"; T="$HOME/cpu_gpu_test"; export LLAMA_SERVER="$T/engine3/build/bin/llama-server" GGUF="$T/gguf" OUT="${OUT:-$T/test3}"
for d in /usr/local/cuda/lib64 "$HOME/cuda/lib64"; do [ -d "$d" ] && export LD_LIBRARY_PATH="$d:${LD_LIBRARY_PATH:-}"; done
[ -f "$T/venv3/bin/activate" ] && . "$T/venv3/bin/activate"
note() { { echo "$1"; echo; echo '```'; tail -n "${3:-60}" "$2" | cut -c1-400; echo '```'; } | $B post; }
save() { local L=() f; for f in tune full; do [ ! -f "$OUT/raw.$f.jsonl" ] || gzip -kf "$OUT/raw.$f.jsonl"; done
  for f in "$OUT"/chosen.json "$OUT"/raw.{tune,full}.jsonl.gz "$T"/{check,tune,full}.txt; do [ ! -f "$f" ] || L+=("$f"); done; $B save test3 "${L[@]}"; }
if [ ! -f "$OUT/GO" ]; then
  bash l4/test3/update_engine.sh > "$T/update.txt" 2>&1 || { note "**Test 3: building the new engine failed.** Automatic post." "$T/update.txt" 30; exit 1; }
  if python3 -u l4/test3/diag.py > "$T/check.txt" 2>&1; then touch "$OUT/GO"; note "**Test 3: the check says GO.** Tune and full start now. Automatic post." "$T/check.txt" 80
  else note "**Test 3: the check says NO GO.** Nothing runs now, waiting for Feri. Automatic post." "$T/check.txt" 80; exit 1; fi
fi
python3 -u l4/test3/run.py tune > "$T/tune.txt" 2>&1; e=$?; note "**Test 3: tune ended (exit $e).** Automatic post." "$T/tune.txt" 25; [ $e = 0 ] || exit $e
python3 -u l4/test3/run.py full > "$T/full.txt" 2>&1 & P=$!; n=0      # posts after every pass
while kill -0 $P 2>/dev/null; do sleep 60; m=$(grep -c "^R4" "$T/full.txt" || true); if [ "$m" -gt "$n" ]; then n=$m; [ "$m" -lt 4 ] && { save; note "**Test 3: pass $m of 4 is finished**, not final. Automatic post." "$T/full.txt" 38; }; fi; done
wait $P; e=$?; save; note "**Test 3 ended (exit $e).** Automatic post." "$T/full.txt" 40
