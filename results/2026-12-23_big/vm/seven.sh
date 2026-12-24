#!/bin/bash
# tenzo-l4, 24 Dec: Bielik-7B, LeoLM-7B, Qwen3-8B (order of core cloud_req_core_4). Own directory ~/big: tenzo/ (git archive), hf/, out/, logs/, marks/. Usage, in tmux: seven.sh card | small | wq | main
# card: Mistral-7B on NTREX in four languages, compared on the laptop with the rows of the Colab L4 (big_card.py); then touch ~/big/marks/card_ok or card_fail.
# main: order of core (big_core_7 and big_core_8, 23 Dec 20:46 and 21:07); after card_fail the base is measured again here, all languages, both corpora. qwen3-8b is dropped first if time runs out. phi-4-mini and falcon3-3b on
# WMT24++ come from the queue of cloud. Every finished language is a file, a restart skips it. One retry per step.
B=$HOME/big; mkdir -p $B/{hf,out,logs,marks}; cd $B/tenzo/scripts || exit 1
export PYTHONPATH=$B/tenzo/python HF_HOME=$B/hf PYTHONUNBUFFERED=1 HF_HUB_DISABLE_TELEMETRY=1
PY=${PY:-$B/venv/bin/python}; ALL=eng,ukr,deu,pol,ces,bul,tur,ell
CUT=${CUT:-$(date -ud '2026-12-24 13:30' +%s)}                 # 15:30 in Warsaw: the machine is deleted about 16:30 with its disk
free() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -n 1; }
step() { # model corpus languages extra
  local k=$1.$2.${3//,/_} left; [ -f $B/marks/$k ] && return
  for t in 1 2 3; do
    while [ $(free) -lt ${NEED:-17500} ] && [ $(date +%s) -lt $CUT ]; do touch ~/keep-alive; echo "$(date +%F_%T) $k waits, free $(free) MiB"; sleep 120; done    # processes of the others are never touched
    left=$((CUT - $(date +%s))); [ $left -lt 600 ] && { echo "$(date +%F_%T) no time for $k"; return; }
    echo "$(date +%F_%T) start $k try $t"
    timeout $left $PY bits_measure.py --model $1 --rows 5 --stage $2 --no-lstar --levels 8,11,16,23,32,64 --extra ${4:-noq,q4_0} --langs $3 --out ${OUT:-$B/out} >> $B/logs/$1.log 2>&1 && { touch $B/marks/$k; echo "$(date +%F_%T) done $k"; return; }
    tail -n 3 $B/logs/$1.log | cut -c1-300; sleep 30; done; echo "$(date +%F_%T) FAILED $k"; }
drop() { ls $B/marks | grep -q "^$1.$2" || return; find $B/hf/hub/models--$3 -type l -exec readlink -f {} \; | grep "^$B/hf/hub/blobs/" | sort -u | xargs -r rm -f; rm -rf $B/hf/hub/models--$3; }        # own weights, once the last stage of the model is done
case $1 in
  card) step mistral-7b ntrex eng,pol,deu,ukr;;
  small) NEED=12500; step phi-4-mini wmt24pp $ALL noq; drop phi-4-mini wmt24pp microsoft--Phi-4-mini-instruct; step falcon3-3b wmt24pp $ALL noq; drop falcon3-3b wmt24pp tiiuae--Falcon3-3B-Base;;        # beside a neighbour on the card
  wq) NEED=15800; OUT=$B/out_wq; CUT=$(date -ud '2026-12-24 13:25' +%s)    # weights quantized (order big_10, 24 Dec): no start after 15:15 EET; beside a neighbour of ~6 GB
      step bielik-7b wq eng,pol,deu; step leolm-7b wq eng,pol,deu; step bielik-7b wq ukr; step leolm-7b wq ukr
      drop bielik-7b wq.ukr speakleash--Bielik-7B-v0.1; drop leolm-7b wq.ukr LeoLM--leo-mistral-hessianai-7b
      step mistral-7b wq eng,pol,deu,ukr                                                                    # the base of the pair
      step qwen3-8b wq $ALL;;
  main) [ -f $B/marks/card_ok ] || [ -f $B/marks/card_fail ] || { echo "card check first"; exit 1; }
        [ -f $B/marks/card_ok ] || step mistral-7b ntrex $ALL
        step bielik-7b ntrex $ALL; step leolm-7b ntrex $ALL
        [ -f $B/marks/card_ok ] || step mistral-7b wmt24pp $ALL
        drop mistral-7b ntrex mistralai--Mistral-7B-v0.1
        step bielik-7b wmt24pp $ALL; drop bielik-7b wmt24pp speakleash--Bielik-7B-v0.1; step leolm-7b wmt24pp $ALL; drop leolm-7b wmt24pp LeoLM--leo-mistral-hessianai-7b
        step phi-4-mini wmt24pp $ALL noq; step falcon3-3b wmt24pp $ALL noq
        step qwen3-8b ntrex $ALL;;
  *) echo "card | main"; exit 1;;
esac
echo "$(date +%F_%T) SEVEN $1 END"
