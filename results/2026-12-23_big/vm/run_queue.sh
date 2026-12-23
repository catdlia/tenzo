#!/bin/bash
# Spare path (tenzo-big over ssh). One model after another from ~/queue.txt ("model|arguments"); needs ~/marks/gates_ok. One model ahead is downloaded; weights are deleted after their model.
. ~/tenzo/results/2026-12-23_big/vm/env.sh
cd $S
[ -f ~/marks/gates_ok ] || { echo "gates first"; exit 1; }
[ -s ~/queue.txt ] || { echo "no ~/queue.txt"; exit 1; }
FULL="--stage ntrex --no-lstar --levels 8,11,16,23,32,64 --extra noq,q4_0 --langs eng,ell,ukr,deu,pol,ces,bul,tur"
todo() { while IFS='|' read -r m a; do [ -z "$m" ] || [ -f ~/marks/done_$m ] || [ -f ~/marks/failed_$m ] || echo "$m"; done < ~/queue.txt; }
fetch() { for t in 1 2 3; do [ -f ~/marks/fetch_$1 ] && return; $PY $V/fetch.py $1 > ~/logs/fetch_$1.log 2>&1 && touch ~/marks/fetch_$1; done; [ -f ~/marks/fetch_$1 ] || touch ~/marks/failed_$1; }
while m=$(todo | head -1); [ -n "$m" ]; do
  fetch $m; [ -f ~/marks/failed_$m ] && continue
  next=$(todo | sed -n 2p); [ -n "$next" ] && [ $(df --output=avail -BG / | tail -1 | tr -dc 0-9) -gt 75 ] && { fetch $next & }
  a=$(grep "^$m|" ~/queue.txt | cut -d'|' -f2-)
  for try in 1 2; do echo "$(date +%F_%T) start $m try $try"; $PY big_measure.py --model $m ${a:-$FULL} --out ~/out/bits >> ~/logs/$m.log 2>&1 && { touch ~/marks/done_$m; break; }; tail -3 ~/logs/$m.log; done
  [ -f ~/marks/done_$m ] || touch ~/marks/failed_$m
  wait; d=$(tail -1 ~/logs/fetch_$m.log); case "$d" in $HOME/hf/hub/models--*/snapshots/*) rm -rf "${d%/snapshots/*}";; esac
  echo "$(date +%F_%T) end $m $(ls ~/marks | grep $m | tr '\n' ' ')"
done
echo "$(date +%F_%T) queue empty"
