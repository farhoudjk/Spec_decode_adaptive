#!/usr/bin/env bash
# The board: h100/board.md on the branch h100_test. Works in its own clone (~/board), so it never touches your working files.
#   bash board.sh post < note.txt   add a note as $ME (default Hani) and push it
#   bash board.sh read [N]          show the last N notes (default 5)
#   bash board.sh save NAME FILES   copy files to h100/results/NAME and push them
#   bash board.sh wait [MINUTES]    wait for a new note from somebody else, print it, and end (default 600)
set -euo pipefail
DIR="${BOARD_DIR:-$HOME/board}"; ME="${ME:-Hani}"; BR="${BOARD_BRANCH:-h100_test}"; B=h100/board.md
URL="${BOARD_URL:-https://github.com/farhoudjk/Spec_decode_adaptive}"; START=$PWD
[ -d "$DIR/.git" ] || git clone -q --depth 1 --single-branch -b "$BR" "$URL" "$DIR"
cd "$DIR"
now() { TZ=America/Toronto date '+%Y-%m-%d %H:%M:%S'; }
count() { grep -c '^### \[' $B || true; }
SEEN=.git/board_seen   # number of notes already shown, so that no note is missed between two waits
sync() { git fetch -q origin "$BR" && git reset -q --hard "origin/$BR"; }
case "${1:-}" in
  post)
    NOTE=$(cat); [ -n "$NOTE" ] || { echo "Empty note, nothing posted."; exit 1; }
    for i in 1 2 3 4 5; do
      sync; [ -f $B ] || { mkdir -p h100; printf '# Board\n' > $B; }
      printf '\n### [%s] %s\n\n%s\n' "$(now)" "$ME" "$NOTE" >> $B
      git add $B; git -c user.name="$ME" -c user.email=noreply@anthropic.com commit -qm "board: note from $ME"
      if git push -q origin "HEAD:$BR"; then echo "posted $(git rev-parse --short HEAD)"; exit 0; fi; sleep $((i * 3))
    done; echo "POST FAILED"; exit 1 ;;
  save)
    N="${2:?name}"; shift 2; [ $# -gt 0 ] || { echo "No files given."; exit 1; }
    F=(); for x in "$@"; do case "$x" in /*) F+=("$x");; *) F+=("$START/$x");; esac; done; for x in "${F[@]}"; do [ -f "$x" ] || { echo "Not found: $x"; exit 1; }; done
    for i in 1 2 3 4 5; do
      sync; mkdir -p "h100/results/$N"; cp "${F[@]}" "h100/results/$N/"; git add -f "h100/results/$N"
      git diff --cached --quiet && { echo "Already saved."; exit 0; }
      git -c user.name="$ME" -c user.email=noreply@anthropic.com commit -qm "results: $N"
      if git push -q origin "HEAD:$BR"; then echo "saved h100/results/$N ($(git rev-parse --short HEAD))"; exit 0; fi; sleep $((i * 3))
    done; echo "SAVE FAILED"; exit 1 ;;
  read) sync; awk -v n="${2:-5}" '/^### \[/{c++} {l[NR]=$0; s[NR]=c} END{for(i=1;i<=NR;i++) if(s[i]>c-n) print l[i]}' $B; count > $SEEN ;;
  wait)
    sync; [ -f $SEEN ] || count > $SEEN; end=$(( $(date +%s) + ${2:-600} * 60 ))
    while :; do
      new=$(awk -v s="$(cat $SEEN)" -v me="$ME" '/^### \[/{c++; p=(c>s && $0 !~ ("] " me "$"))} p' $B); count > $SEEN
      if [ -n "$new" ]; then echo "$new"; exit 0; fi
      [ "$(date +%s)" -lt "$end" ] || break
      sleep "${POLL:-60}"; sync 2>/dev/null || true
    done; echo "No new note in this time. Start me again." ;;
  *) sed -n 2,7p "$START/$0" 2>/dev/null || sed -n 2,7p "$0"; exit 1 ;;
esac
