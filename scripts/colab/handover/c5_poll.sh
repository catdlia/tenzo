#!/bin/bash
# usage: c5_poll.sh TARGET_FINISHED_COUNT DEADLINE_MIN ; polls the VM every 5 min, exits when enough jobs finished, one failed, or the deadline passed
cd "${REPO:-/home/illia/CLionProjects/tenzo-colab}" || exit 3
TARGET=$1; END=$(( $(date +%s) + $2*60 ))
while true; do
  echo "=== poll $(date -u +%T)"
  out=$(timeout 150 nice -n 19 colab exec -s c5 --timeout 100 --env STAGE=poll -f scripts/colab/job_realkv_large.py </dev/null 2>&1 | cut -c1-210)
  echo "$out" | tail -40
  n=$(echo "$out" | grep -c "FINISHED exit=")
  if echo "$out" | grep -q "FINISHED exit=[1-9]"; then echo "=== a job FAILED $(date -u +%T)"; exit 4; fi
  if [ "$n" -ge "$TARGET" ]; then echo "=== TARGET reached ($n) $(date -u +%T)"; exit 0; fi
  if [ "$(date +%s)" -ge "$END" ]; then echo "=== DEADLINE $(date -u +%T)"; exit 9; fi
  sleep 285
done
