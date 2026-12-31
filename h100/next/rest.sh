#!/usr/bin/env bash
# Waits until the running gpt-oss-20b tests have ended, then runs what is missing in them (it continues, finished runs are kept).   bash h100/next/rest.sh
cd "$(dirname "$0")/../.."; bash -n h100/next/queue.sh || exit 1
busy() { pgrep -u "$(id -u)" -f '^bash h100/next/(queue|night)\.sh|^python3 .*h100/(next|test3)/run\.py' > /dev/null; }
idle=0; until [ $idle -ge 3 ]; do if busy; then idle=0; else idle=$((idle + 1)); fi; sleep "${WAIT:-30}"; done      # idle three times in a row
bash h100/next/queue.sh more; e=$?
source h100/env.sh > /dev/null; echo "**THE WHOLE LIST ENDED (exit $e).** Automatic post. The GPU is idle now: next is test 5 (gpt-oss-120b), after Farhoud's yes about the RAM." | bash h100/board.sh post
