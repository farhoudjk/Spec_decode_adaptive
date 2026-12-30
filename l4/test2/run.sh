#!/usr/bin/env bash
# Test 2: two models, five ways, three repetitions. Rules: RULES.md. Needs test 1's folder ~/cpu_gpu_test (engine source).
#   bash l4/test2/run.sh          everything (about 1 to 1.5 hours on 2 cores)
#   SAMPLES=3 REPS=1 bash l4/test2/run.sh   short trial
set -euo pipefail
SRC="$(cd "$(dirname "$0")" && pwd)"; DIR="$HOME/cpu_gpu_test/test2"; mkdir -p "$DIR"; cd "$DIR"
export PATH="/usr/local/cuda/bin:$PATH"; ENGINE="$HOME/cpu_gpu_test/llama.cpp"
[ "$(git -C "$ENGINE" rev-parse --short=7 HEAD)" = a730967 ] || { echo "STOP: engine source not found or wrong version"; exit 1; }
CORES=$(lscpu -p=core,socket | grep -v '^#' | sort -u | wc -l); VCPU=$(nproc); [ "$CORES" -le "$VCPU" ] || CORES=$VCPU
RAM=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo); LAYERS=2; [ "$RAM" -lt 11 ] || LAYERS=4
export THREADS="$CORES"; [ "$VCPU" -eq "$CORES" ] || THREADS="$CORES $VCPU"
{ echo "== Test 2 =="; date; grep -m1 "model name" /proc/cpuinfo; echo "Real cores: $CORES, vCPUs: $VCPU, free RAM: $RAM GB, layers in the test: $LAYERS"; uptime; } | tee machine.txt
if [ -n "${FAKE_GPU:-}" ]; then G="-DGGML_CUDA=OFF"; else G="-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=native"; fi
cp "$SRC/split_bench2.cpp" "$SRC/CMakeLists.txt" .
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DGGML_DIR="$ENGINE/ggml" $G > build.log 2>&1 || { tail -30 build.log; echo "STOP: configuring failed"; exit 1; }
cmake --build build --target split_bench2 -j "$VCPU" >> build.log 2>&1 || { grep -iE "error" build.log | head -20; tail -15 build.log; echo "STOP: building failed"; exit 1; }
echo "Built."
for rep in $(seq 1 "${REPS:-3}"); do for m in 20b qwen; do
  mkdir -p "run_${m}_$rep"; cp "$SRC/loads_$m.bin" "run_${m}_$rep/loads.bin"
  echo; echo "== $m, repetition $rep, $(date +%H:%M:%S) =="
  (cd "run_${m}_$rep" && ../build/split_bench2 full "$LAYERS" ${SAMPLES:-} 2>&1 | grep -v "^repack:" | tee log.txt); rm -f "run_${m}_$rep/loads.bin"
  mv "run_${m}_$rep/results.csv" "results_${m}_$rep.csv"
done; done
python3 -I "$SRC/summary.py" "$DIR" | tee summary.txt
echo "FINISHED. Save: machine.txt summary.txt results_*.csv run_*/log.txt"
