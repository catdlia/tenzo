#!/bin/bash
# tenzo-l4, 24 Dec: Bielik-7B, LeoLM-7B, Qwen3-8B (order of core cloud_req_core_4). Own directory ~/big: tenzo/ (git archive), hf/, out/, logs/, marks/. Usage, in tmux: seven.sh card | main | extra
# card: Mistral-7B on NTREX in four languages, compared on the laptop with the rows of the Colab L4 (big_card.py); then touch ~/big/marks/card_ok or card_fail.
# main: order of core (big_core_7, 23 Dec 20:46); after card_fail the base is measured again here, all languages, both corpora. qwen3-8b is dropped first if time runs out. extra: phi-4-mini and falcon3-3b on
# WMT24++, only if cloud has not done them. Every finished language is a file, a restart skips it. One retry per step.
B=$HOME/big; mkdir -p $B/{hf,out,logs,marks}; cd $B/tenzo/scripts || exit 1
export PYTHONPATH=$B/tenzo/python HF_HOME=$B/hf PYTHONUNBUFFERED=1 HF_HUB_DISABLE_TELEMETRY=1
PY=${PY:-$HOME/venv/bin/python}; ALL=eng,ukr,deu,pol,ces,bul,tur,ell
step() { # model corpus languages
  local k=$1.$2.${3//,/_}; [ -f $B/marks/$k ] && return
  for t in 1 2; do echo "$(date +%F_%T) start $k try $t"
    $PY bits_measure.py --model $1 --rows 5 --stage $2 --no-lstar --levels 8,11,16,23,32,64 --extra ${4:-noq,q4_0} --langs $3 --out $B/out >> $B/logs/$1.log 2>&1 && { touch $B/marks/$k; echo "$(date +%F_%T) done $k"; return; }
    tail -n 3 $B/logs/$1.log; done; echo "$(date +%F_%T) FAILED $k"; }
case $1 in
  card) step mistral-7b ntrex eng,pol,deu,ukr;;
  main) [ -f $B/marks/card_ok ] || [ -f $B/marks/card_fail ] || { echo "card check first"; exit 1; }
        [ -f $B/marks/card_ok ] || step mistral-7b ntrex $ALL
        step bielik-7b ntrex $ALL; step leolm-7b ntrex $ALL
        [ -f $B/marks/card_ok ] || step mistral-7b wmt24pp $ALL
        step bielik-7b wmt24pp $ALL; step leolm-7b wmt24pp $ALL
        step qwen3-8b ntrex $ALL;;
  extra) step phi-4-mini wmt24pp $ALL noq; step falcon3-3b wmt24pp $ALL noq;;
  *) echo "card | main | extra"; exit 1;;
esac
echo "$(date +%F_%T) SEVEN $1 END"
