#!/bin/bash
# tenzo-l4: power off after 45 minutes without work. Usage: idle_watch.sh dry|live. ~/keep-alive newer than 2 h holds it.
# Idle = GPU at 0 % in every sample, no python/cmake/llama process of user tenzo, load average below 0.5. One check in 5 minutes, 9 idle checks in a row.
MODE=$1; LOG=~/idle_watch.log; n=0
while true; do
  gpu=0; for i in 1 2 3; do u=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null | head -1); [ "${u:-100}" = 0 ] || gpu=1; sleep 5; done
  procs=$(ps -u tenzo -o comm= | grep -cE '^(python|cmake|llama|kv_plan|cc1plus|ninja|make|nvcc|cicc|cudafe|ptxas)')
  load=$(awk '{print ($1 >= 0.5)}' /proc/loadavg)
  keep=$(find ~/keep-alive -mmin -120 2>/dev/null | wc -l)
  if [ $gpu = 0 ] && [ "$procs" = 0 ] && [ "$load" = 0 ] && [ "$keep" = 0 ]; then n=$((n+1)); else n=0; fi
  echo "$(date -u +%F_%T) gpu_busy=$gpu procs=$procs load_high=$load keep=$keep idle_checks=$n mode=$MODE" >> $LOG
  if [ $n -ge 9 ]; then echo "$(date -u +%F_%T) IDLE 45 min, mode=$MODE" >> $LOG; [ "$MODE" = live ] && sudo -n poweroff; n=0; fi
  sleep ${STEP:-285}
done
