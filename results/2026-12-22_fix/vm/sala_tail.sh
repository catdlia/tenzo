#!/bin/bash
# Night of 23-24.12 without an operator: finishes F-T16 on Salamandra-2B and starts nothing else (F-T18 is not run). sala_tail.sh QUEUE2_PID SENS_PID
# queue2.sh would go on to Qwen3-4B after the plans, so it is killed once the running measurement has ended; its terminal closes and takes the far.sh it has just started with it.
cd ~/fix; O=~/fix/out; say(){ echo "$(date -u +%F_%T) $*" >> queue.log; }
while s=$(ps -o stat= -p $2) && [ "${s:0:1}" != Z ]; do sleep 5; done
[ "$(ps -o args= -p $1)" = "bash /home/tenzo/fix/queue2.sh" ] && kill -KILL $1; sleep 5
while pgrep -f "^bash far.sh salamandra-2b" > /dev/null; do say far.sh of queue2 still alive; sleep 30; done
card(){ while [ -f ~/card_free ] && [ ! -f ~/card_free_after_big ]; do sleep 60; done; }      # the card belongs to `big` in between
if ! grep -q "done sens_ntrex_ell" logs/salamandra-2b.txt; then
  card; say salamandra-2b sens incomplete, one more try
  PYTHONPATH=$HOME/fix/tenzo/python HF_HOME=$HOME/fix/hf PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 venv/bin/python tenzo/scripts/kv_alloc_measure.py sens --model salamandra-2b --langs deu,tur,ell --rows 8 --device cuda --out $O >> logs/salamandra-2b.txt 2>&1
fi
card; bash far.sh salamandra-2b
[ "$(ls $O/salamandra-2b/far_{ntrex,flores}_{ukr,pol,ces,bul}.csv 2>/dev/null | wc -l)" = 8 ] && say F-T16 DONE || say F-T16 FAILED
