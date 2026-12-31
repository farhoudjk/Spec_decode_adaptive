#!/usr/bin/env bash
# Stops the running tests of this folder and starts go.sh again in tmux ("next"). Finished runs are kept, only the run in progress starts again.   bash l4/next/restart.sh
cd "$(dirname "$0")/../.." || exit 1; bash -n l4/next/go.sh || exit 1
for s in rest next; do tmux kill-session -t $s 2>/dev/null; done; sleep 2
pkill -f '^bash l4/next/(go|rest)\.sh'; pkill -f 'python3 .*l4/next/run\.py'; sleep 2; pkill -f "^$HOME/cpu_gpu_test/engine3/build/bin/llama-server"
for _ in $(seq 60); do pgrep -f "^$HOME/cpu_gpu_test/engine3/build/bin/llama-server" > /dev/null || break; sleep 1; done
tmux new -d -s next 'bash l4/next/go.sh' && sleep 1 && pgrep -af '^bash l4/next/go\.sh' && echo "STARTED. The first test begins in about 2 minutes."
