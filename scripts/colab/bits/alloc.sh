#!/bin/bash
# Allocation loop for one named session, then boot.sh. Never touches another session.
#   alloc.sh <session> "<GPU[:queue] list in the order of the attempts>" <watchdog seconds> <commit> <default queue>
# FLOOR: the balance under which nothing is allocated (300-unit cap of the owner = 298.25; default keeps 15 in hand).
cd "$(dirname "$0")/../../.." || exit 3
S=$1; FLOOR=${FLOOR:-313}
has() { timeout 60 colab sessions </dev/null 2>&1 | grep -qF "[$S]"; }
if has; then echo "session $S exists already"; exit 1; fi
while :; do
  b=$(timeout 60 colab usage </dev/null 2>&1 | grep -oE 'balance: [0-9.]+' | grep -oE '[0-9.]+')
  if [ -n "$b" ] && awk "BEGIN{exit !($b < $FLOOR)}"; then echo "balance $b below $FLOOR: stop"; exit 2; fi
  # FAST_FROM="YYYY-MM-DD HH:MM" (core 40): from then on each card is asked about every 3 minutes: one retry inside `colab new`
  # instead of three (it keeps the check of an uncertain request), and a short pause
  if [ -n "$FAST_FROM" ] && [ "$(date +%s)" -ge "$(date -d "$FAST_FROM" +%s)" ]; then export COLAB_CLI_ASSIGN_RETRIES=1; SLEEP=20; fi
  for gq in $2; do
    g=${gq%%:*}; q=$5; [ "$g" != "$gq" ] && q=${gq#*:}
    # T4_AFTER="YYYY-MM-DD HH:MM": the T4 entry is asked only from that time on (core 38)
    [ "$g" = T4 ] && [ -n "$T4_AFTER" ] && [ "$(date +%s)" -lt "$(date -d "$T4_AFTER" +%s)" ] && continue
    o=$(timeout 400 colab new -s "$S" --gpu $g </dev/null 2>&1 | tail -3)
    echo "$(date +%T) $g: $(echo "$o" | tail -1 | cut -c1-110)"
    if echo "$o" | grep -q READY; then timeout 60 colab usage </dev/null 2>&1 | head -3; exec scripts/colab/bits/boot.sh "$S" "$3" "$4" "$q"; fi
    has && { echo "session $S without READY, stopping it"; timeout 90 colab stop -s "$S" </dev/null 2>&1 | tail -1; }
  done
  sleep ${SLEEP:-600}
done
