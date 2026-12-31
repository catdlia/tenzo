#!/bin/bash
# core 75: before the pair's forecast a session costs at most N seconds, then it is stopped.
#   forecast_guard.sh <session> <log of alloc.sh> <seconds after READY>
cd "$(dirname "$0")/../../.." || exit 3
S=$1; A=$2; N=$3; T_=/tmp/tenzo-colab-scratch
until grep -q 'Session READY' "$A" 2>/dev/null; do sleep 20; done
end=$(($(date +%s) + N))
seen() { timeout 90 colab download -s "$S" /content/bits_run.log $T_/guard_$S.log </dev/null >/dev/null 2>&1
  grep -q 'forecast of the whole pair' $T_/guard_$S.log 2>/dev/null; }
while [ $(($(date +%s) + 120)) -lt $end ]; do sleep 120; seen && { echo "$(date +%T) forecast seen"; exit 0; }; done
sleep $((end - $(date +%s) > 0 ? end - $(date +%s) : 0))
seen && { echo "$(date +%T) forecast seen"; exit 0; }
echo "$(date +%T) no forecast $N s after READY: stopping $S"; timeout 90 colab stop -s "$S" </dev/null 2>&1 | tail -1
