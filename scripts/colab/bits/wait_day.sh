#!/bin/bash
# Quiet waiter for a chained session (after.sh): the first look after MIN seconds, then every 5 min; ends on a new DA13/DA14 line or
# error in the collected log, a new letter, the end of the allocation or of the collector, or MAX seconds. Local files only.
#   wait_day.sh <session> <MIN> <MAX> [allocation unit]
S=$1; MIN=$2; MAX=$3; U=${4:-colab-after-n4}; QD=/home/illia/CLionProjects/untitled/.agents/run/queue; LOG=/tmp/tenzo-colab-scratch/logs/$S.log; B=/tmp/tenzo-colab-scratch/wait_$S.base
q() { ls $QD | grep -E '^(cloud|colab)_' | sort; }
PAT=${PAT:-'^DA13EST|^DA13GATE|^DA13 |^DA14|^RETRY|Traceback|OutOfMemory|PLAN END .* rc=[1-9]'}      # PAT: what in the log or in autopub.log wakes
e() { tr '\r' '\n' < $LOG 2>/dev/null | grep -aE "$PAT"; grep -aE "$PAT" /tmp/tenzo-colab-scratch/autopub.log 2>/dev/null; journalctl --user -u $U --no-pager -o cat | grep -E 'SETUP FAILED|NO VM WATCHDOG|balance .* below|exists already'; }
alive() { systemctl --user is-active -q $U.service || systemctl --user is-active -q colab-collect-$S.service; }
[ -f $B.q ] || { q > $B.q; : > $B.e; }
t0=$SECONDS
while :; do
  sleep $(( SECONDS - t0 < MIN ? MIN - (SECONDS - t0) : 300 ))
  e > $B.now
  if [ "$(q)" != "$(cat $B.q)" ] || ! cmp -s $B.now $B.e || ! alive || [ $((SECONDS - t0)) -ge $MAX ]; then break; fi
done
date; echo "allocation: $(systemctl --user is-active $U.service)  collector: $(systemctl --user is-active colab-collect-$S.service)"
journalctl --user -u $U --no-pager -o cat | grep -E ': |BOOT OK' | tail -2 | cut -c1-150
echo "new log lines:"; grep -vxFf $B.e $B.now | cut -c1-250; cp $B.now $B.e
echo "new letters:"; q | grep -vxFf $B.q; q > $B.q
tr '\r' '\n' < $LOG 2>/dev/null | grep -aE '^PLAN START|^\[.* done ' | tail -2 | cut -c1-160
