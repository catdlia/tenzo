#!/bin/bash
# Quiet waiter of a day order: the first look after MIN seconds, then every 5 min; ends on a new gate line or error in the collected
# log, a new letter, the end of the collector, or MAX seconds. Looks at local files only.   wait_da11.sh <session> [MIN] [MAX]
S=$1; MIN=${2:-1800}; MAX=${3:-3600}; QD=/home/illia/CLionProjects/untitled/.agents/run/queue; LOG=/tmp/tenzo-colab-scratch/logs/$S.log; B=/tmp/tenzo-colab-scratch/wait_$S.base
q() { ls $QD | grep -E '^(cloud|colab)_' | sort; }
e() { tr '\r' '\n' < $LOG 2>/dev/null | grep -aE '^DA11GATE|^DA11 |^COMPAT|Traceback|OutOfMemory|PLAN END .* rc=[1-9]'; }
[ -f $B.q ] || { q > $B.q; : > $B.e; }
t0=$SECONDS
while :; do
  sleep $(( SECONDS - t0 < MIN ? MIN - (SECONDS - t0) : 300 ))
  e > $B.now
  if [ "$(q)" != "$(cat $B.q)" ] || ! cmp -s $B.now $B.e || ! systemctl --user is-active -q colab-collect-$S.service || [ $((SECONDS - t0)) -ge $MAX ]; then break; fi
done
date; echo "collector: $(systemctl --user is-active colab-collect-$S.service)"
echo "new log lines:"; grep -vxFf $B.e $B.now | cut -c1-250; cp $B.now $B.e
echo "new letters:"; q | grep -vxFf $B.q; q > $B.q
tr '\r' '\n' < $LOG | grep -aE '^PLAN START|^\[.* done ' | tail -2 | cut -c1-160
