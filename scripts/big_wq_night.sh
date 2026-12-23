#!/bin/bash
# Laptop, tmux: the weight stage of the 9B trio to its end without an agent. Every Modal function has its timeout (3600 s). No surcharge is printed anywhere.
cd "$(dirname "$0")/.."; M=~/.venvs/modal/bin/modal; RAW=$HOME/tenzo-big-raw; Q=/home/illia/CLionProjects/untitled/.agents/run/queue; L=eng,ukr,bul,pol; DST=results/2026-12-23_big/wq_9b
log() { echo "$(date '+%F %T') $*"; }
live() { $M app list --json | python3 -c "import json,sys;[print(a['app_id']) for a in json.load(sys.stdin) if a['description']=='tenzo-big' and a['state']!='stopped']"; }
collect() { # models: copy, gate, reduce to CSV + meta, commit
  $M volume get tenzo-big out/wq $RAW --force > /dev/null 2>&1
  python3 scripts/big_wq_gate.py $RAW/wq $RAW/trio $L "$@" > $RAW/gate_wq.txt 2>&1 || { log "GATE FAILED"; tail -n 3 $RAW/gate_wq.txt; return 1; }
  for m in "$@"; do mkdir -p $DST/$m.legacy32; cp $RAW/wq/$m.legacy32/{meta.json,ntrexwq_*.csv} $DST/$m.legacy32/; done
  git add $DST && git commit -qm "data(big): weights quantized, $*, NTREX in four languages, gates passed" && git push -q; log "COMMITTED $*"; }
letter() { echo "Від big (автоматично), $(date '+%d.%m %H:%M'). $1 Коміт $(git rev-parse --short HEAD), $DST/<модель>.legacy32/ (ntrexwq_<мова>.csv, meta.json), мови $L, гейти пройдено. Доплат не друкував." > $Q/$2; }
finish() { for i in $(live); do $M app stop $i --yes; done; for m in mamaylm-9b bggpt-9b gemma-2-9b-it; do $M run scripts/big_modal.py::drop --model $m 2>&1 | grep -a ^left; sleep 30; done; log "live apps: $(live)"; $M billing summary | grep -E 'Ephem|Volumes'; log "WQ NIGHT END"; }
for i in $(seq 120); do $M volume ls tenzo-big out/wq/bggpt-9b.legacy32 2>/dev/null | grep -q ntrexwq_pol.npz && [ -z "$(live)" ] && break; sleep 60; done       # the pair, started before this script; 2 h at most
collect mamaylm-9b bggpt-9b && letter "Ваги трійки 9B, перший крок: mamaylm-9b і bggpt-9b готові." core_big_13.txt || { finish; exit 1; }
timeout 4500 $M run --detach scripts/big_modal.py::diagnose --model gemma-2-9b-it --langs $L --old --out wq --args "--stage wq --levels 8,11,16,23,32,64" > $RAW/m_wq_gemma-2-9b-it.log 2>&1 || log "gemma-2-9b-it: run failed"
grep -a SPEND $RAW/m_wq_gemma-2-9b-it.log | tail -n 1
collect mamaylm-9b bggpt-9b gemma-2-9b-it && letter "Ваги трійки 9B: готова й база gemma-2-9b-it, тобто всі три моделі." core_big_14.txt
finish
