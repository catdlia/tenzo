#!/bin/bash
# One model after another from ~/queue.txt ("model|arguments of big_measure.py"; may be edited on the way). Finished models are in ~/marks/done_*; the next two are downloaded while one runs.
. ~/tenzo/results/2026-12-23_big/vm/env.sh
cd $S
FULL="--stage ntrex --no-lstar --levels 8,11,16,23,32,64 --extra noq,q4_0 --langs eng,ell,ukr,deu,pol,ces,bul,tur"
todo() { while IFS='|' read -r m a; do [ -z "$m" ] || [ -f ~/marks/done_$m ] || [ -f ~/marks/failed_$m ] || echo "$m"; done < ~/queue.txt; }
fetcher() { while [ -n "$(todo)" ]; do for m in $(todo | head -3); do [ -f ~/marks/fetch_$m ] || { $PY $V/fetch.py $m > ~/logs/fetch_$m.log 2>&1 && touch ~/marks/fetch_$m; }; done; sleep 20; done; }
fetcher & FP=$!
while m=$(todo | head -1); [ -n "$m" ]; do
  until [ -f ~/marks/fetch_$m ]; do sleep 5; done
  a=$(grep "^$m|" ~/queue.txt | cut -d'|' -f2-)
  for try in 1 2; do echo "$(date +%F_%T) start $m try $try"; $PY big_measure.py --model $m ${a:-$FULL} --out ~/out/bits >> ~/logs/$m.log 2>&1 && { touch ~/marks/done_$m; break; }; tail -3 ~/logs/$m.log; done
  [ -f ~/marks/done_$m ] || touch ~/marks/failed_$m
  echo "$(date +%F_%T) end $m $(ls ~/marks | grep $m | tr '\n' ' ')"
done
kill $FP 2>/dev/null; echo "$(date +%F_%T) queue empty"
