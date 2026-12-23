#!/bin/bash
# Laptop side: sleeps until something needs the agent: a new order or letter in the queue, a new end-of-run marker or an
# error in the VM log, the end of a collector or allocator, or MAX seconds. Looks every 5 min at local files, every 10 min at the queue.
#   wait_event.sh <session> [max seconds]
S=$1; MAX=${2:-3600}; QD=/home/illia/CLionProjects/untitled/.agents/run/queue; LOG=/tmp/tenzo-colab-scratch/logs/$S.log
q() { ls $QD | grep -E '^(cloud|colab)_' | sort; }
m() { grep -cE 'PLAN END [0-9]|NEEDLE BUILD rc=[0-9]|NOISE0 (PASS|FAIL)|GGUFPILOT (PASS|FAIL)|GGUFGATE (PASS|FAIL)|Traceback|RETRY|OutOfMemory|GATE FAILED|LONG A|CLONE FAILED|deu_02 .*tok' $LOG 2>/dev/null; }
u() { systemctl --user is-active colab-collect-$S.service colab-alloc-$S.service 2>/dev/null | tr '\n' ' '; }
q0=$(q); m0=$(m); u0=$(u); i=0
while [ $SECONDS -lt $MAX ]; do
  sleep 300; i=$((i+1))
  [ "$(m)" != "$m0" ] && { echo "EVENT log: $(grep -E 'PLAN END [0-9]|NEEDLE BUILD rc=[0-9]|NOISE0 (PASS|FAIL)|GGUFPILOT (PASS|FAIL)|GGUFGATE (PASS|FAIL)|Traceback|RETRY|OutOfMemory|GATE FAILED|LONG A|CLONE FAILED|deu_02 .*tok' $LOG | tail -2)"; break; }
  [ "$(u)" != "$u0" ] && { echo "EVENT units: $u0 -> $(u)"; break; }
  [ $((i%2)) -eq 0 ] && [ "$(q)" != "$q0" ] && { echo "EVENT queue:"; diff <(echo "$q0") <(q); break; }
done
date; tail -n 3 $LOG | tail -c 600; journalctl --user -u colab-collect-$S --no-pager -o cat | tail -4 | cut -c1-160
