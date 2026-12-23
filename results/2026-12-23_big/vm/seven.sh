#!/bin/bash
# tenzo-l4, 24 Dec: Bielik-7B, LeoLM-7B, Qwen3-8B (order of core cloud_req_core_4). Own directory ~/big: tenzo/ (git archive), hf/, out/, logs/, marks/. Usage, in tmux: seven.sh card | base | main
# card: Mistral-7B on NTREX in four languages, to be compared on the laptop with the rows of the Colab L4 (big_card.py). base: the rest of Mistral, if the card check fails.
# main: needs ~/big/marks/card_ok or base_ok. Every finished language is a file, a restart skips it. One retry per step. bits_measure.py is the script of all rows of this study.
B=$HOME/big; mkdir -p $B/{hf,out,logs,marks}; cd $B/tenzo/scripts || exit 1
export PYTHONPATH=$B/tenzo/python HF_HOME=$B/hf PYTHONUNBUFFERED=1 HF_HUB_DISABLE_TELEMETRY=1
PY=${PY:-$HOME/venv/bin/python}; ALL=eng,ukr,deu,pol,ces,bul,tur,ell
step() { # model corpus languages
  local k=$1.$2.${3//,/_}; [ -f $B/marks/$k ] && return
  for t in 1 2; do echo "$(date +%F_%T) start $k try $t"
    $PY bits_measure.py --model $1 --rows 5 --stage $2 --no-lstar --levels 8,11,16,23,32,64 --extra noq,q4_0 --langs $3 --out $B/out >> $B/logs/$1.log 2>&1 && { touch $B/marks/$k; echo "$(date +%F_%T) done $k"; return; }
    tail -n 3 $B/logs/$1.log; done; echo "$(date +%F_%T) FAILED $k"; }
case $1 in
  card) step mistral-7b ntrex eng,pol,deu,ukr;;
  base) step mistral-7b ntrex $ALL; step mistral-7b wmt24pp $ALL;;
  main) [ -f $B/marks/card_ok ] || [ -f $B/marks/base_ok ] || { echo "card check first"; exit 1; }
        step bielik-7b ntrex $ALL; step leolm-7b ntrex $ALL; step qwen3-8b ntrex $ALL; step bielik-7b wmt24pp $ALL; step leolm-7b wmt24pp $ALL;;
  *) echo "card | base | main"; exit 1;;
esac
echo "$(date +%F_%T) SEVEN $1 END"
