#!/bin/bash
# D-A13: publishes each finished part by itself (gates on the laptop copy first), so that no agent has to wake for it.
# Looks every 10 min; ends after one last pass when the session's collector and allocation are gone. Prints no KL value.
#   autopub_da13.sh <session>        log: /tmp/tenzo-colab-scratch/autopub.log
#   (PUBLISHED per part, MILESTONE AB after the cache parts, MILESTONE V after the weights, PUBFAIL after 3 failed passes, END)
cd "$(dirname "$0")/../../.." || exit 3
S=$1; A=$HOME/tenzo-refs/bits-raw/_colab_da13; L=/tmp/tenzo-colab-scratch/autopub.log; mkdir -p "$(dirname $L)"
N=eng,ukr,deu,pol,ces,bul,tur,ell
AB=("qra-7b ntrex $N" "qra-7b wmt24pp eng,pol,deu" "leolm-llama2-7b ntrex $N" "leolm-llama2-7b wmt24pp eng,pol,deu"
    "llama-2-7b ntrex $N" "llama-2-7b wmt24pp eng,pol,deu" "bggpt-7b ntrex eng,bul,pol,deu,ukr,tur" "bggpt-7b wmt24pp eng,bul,pol,deu")
V=("qra-7b wq eng,pol,deu,ukr" "leolm-llama2-7b wq eng,pol,deu,ukr" "bggpt-7b wq eng,bul,pol,deu" "bielik-7b wq eng,bul" "leolm-7b wq eng,bul")
declare -A fail
done_() { local sub=bits c=$2 x; [ $2 = wq ] && { sub=wq; c=ntrexwq; }
  for x in ${3//,/ }; do git ls-files --error-unmatch results/2026-12-22_req/core_da13/$sub/$1.legacy32/${c}_$x.csv >/dev/null 2>&1 || return 1; done; }
one() { local sub=bits c=$2 x r; [ $2 = wq ] && { sub=wq; c=ntrexwq; }
  done_ "$@" && return
  for x in ${3//,/ }; do [ -f $A/$sub/$1.legacy32/${c}_$x.npz ] && [ -f $A/$sub/$1.legacy32/${c}_$x.csv ] || return; done
  r=$(scripts/colab/bits/publish_da13.sh $1 $2 $3 "data(bits-colab): order D-A13, $1 $2, Colab L4, 74e6e4d3; gates passed" 2>&1)
  if done_ "$@"; then echo "$(date +%T) PUBLISHED $1 $2 $(git log -1 --format=%h) $(echo "$r" | grep -a DA13GATE | tail -1)" >> $L
  else fail["$1 $2"]=$(( ${fail["$1 $2"]:-0} + 1 ))
    [ ${fail["$1 $2"]} = 3 ] && echo "$(date +%T) PUBFAIL $1 $2: $(echo "$r" | tail -3 | tr '\n' ' ' | cut -c1-300)" >> $L; fi; }
mile() { local x; for x in "${@:2}"; do done_ $x || return; done; grep -q "MILESTONE $1\$" $L || echo "$(date +%T) MILESTONE $1" >> $L; }
while :; do
  last=""; systemctl --user is-active -q colab-collect-$S.service || systemctl --user is-active -q colab-after-$S.service || last=1
  for x in "${AB[@]}" "${V[@]}"; do one $x; done
  git status -sb | head -1 | grep -q ahead && git push -q origin HEAD
  mile AB "${AB[@]}"; mile V "${V[@]}"
  [ -n "$last" ] && { echo "$(date +%T) END" >> $L; exit 0; }
  sleep 600
done
