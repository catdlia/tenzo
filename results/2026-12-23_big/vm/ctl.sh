#!/bin/bash
# tenzo-l4, 24 Dec, order big_11 (14:46): the control of the third pair. Weights quantized, NTREX in the two untaught languages ces, tur; runs after the chain "seven.sh wq" ends.
# No language starts after 15:55 EET (13:55 UTC); a run is cut at 14:05 UTC so that the last copy fits before 16:10 EET.
B=$HOME/big; cd $B/tenzo/scripts || exit 1
export PYTHONPATH=$B/tenzo/python HF_HOME=$B/hf PYTHONUNBUFFERED=1 HF_HUB_DISABLE_TELEMETRY=1
while tmux has -t bigwq 2>/dev/null; do sleep 15; done
for job in bielik-7b:ces,tur leolm-7b:tur,ces; do
  m=${job%:*}; l=${job#*:}; left=$(($(date -ud '2026-12-24 14:05' +%s) - $(date +%s)))
  [ $left -lt 600 ] && { echo "$(date +%F_%T) no time for $m ctl $l"; continue; }
  echo "$(date +%F_%T) start $m.wq.ctl $l"
  timeout $left $B/venv/bin/python bits_measure.py --model $m --rows 5 --stage wq --no-lstar --levels 8,11,16,23,32,64 --extra noq --langs $l --out $B/out_wq >> $B/logs/$m.log 2>&1 && echo "$(date +%F_%T) done $m.wq.ctl $l" || echo "$(date +%F_%T) FAILED $m.wq.ctl $l"
done
echo "$(date +%F_%T) CTL END"
