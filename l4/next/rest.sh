#!/usr/bin/env bash
# Waits until the running go.sh has ended, then starts it again: finished runs are kept, only what is missing runs.   bash l4/next/rest.sh
cd "$(dirname "$0")/../.."; bash -n l4/next/go.sh || exit 1
busy() { pgrep -u "$(id -u)" -f '^bash l4/next/go\.sh|^python3 .*l4/next/run\.py' > /dev/null; }
idle=0; until [ $idle -ge 3 ]; do if busy; then idle=0; else idle=$((idle + 1)); fi; sleep "${WAIT:-30}"; done      # idle three times in a row
exec bash l4/next/go.sh
