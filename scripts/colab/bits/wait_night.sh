#!/bin/bash
# quiet night waiter: looks at local files every 10 minutes; ends when the collector has ended (queue finished, session stopped),
# a new letter came, an error is in the collected log, or at the given time.   wait_night.sh <session> <HH:MM of tomorrow or today>
S=$1; QD=/home/illia/CLionProjects/untitled/.agents/run/queue; LOG=/tmp/tenzo-colab-scratch/logs/$S.log
end=$(date -d "$2" +%s); [ $end -lt $(date +%s) ] && end=$(date -d "tomorrow $2" +%s)
q() { ls $QD | grep -E '^(cloud|colab)_' | sort; }; e() { tr '\r' '\n' < $LOG 2>/dev/null | grep -cE 'Traceback|RETRY|OutOfMemory|PLAN END .* rc=[1-9]'; }
q0=$(q); e0=$(e)
while [ $(date +%s) -lt $end ]; do sleep 600
  systemctl --user is-active -q colab-collect-$S.service || { echo "collector ended"; exit; }
  [ "$(q)" != "$q0" ] && { echo "letter: $(q | tr '\n' ' ')"; exit; }
  [ "$(e)" -gt "$e0" ] && { echo "error in log"; tr '\r' '\n' < $LOG | grep -E 'Traceback|RETRY|OutOfMemory|PLAN END .* rc=[1-9]' | tail -2; exit; }
done; echo "time"
