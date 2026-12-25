#!/bin/bash
# D-A17: commits each model's meta.json (six cells) and each pair's power json as soon as they are on the laptop. Looks every
# 10 min; ends after one last pass when the session's collector and allocation are gone.
# Log /tmp/tenzo-colab-scratch/autopub_da17.log: PUBLISHED, PUBFAIL after 3 failed passes, END.   autopub_da17.sh <session>
cd "$(dirname "$0")/../../.." || exit 3
S=$1; A=$HOME/tenzo-refs/bits-raw/_colab_da17/out; R=results/2026-12-22_req/core_da17
L=/tmp/tenzo-colab-scratch/autopub_da17.log; mkdir -p "$(dirname $L)"
M="dev/mistral-7b dev/gemma-2-9b-it dev/gemma-3-4b-pt dev/llama-2-7b devtest/bielik-7b devtest/leolm-7b devtest/mamaylm-9b devtest/bggpt-9b devtest/mamaylm-4b devtest/bggpt-4b devtest/qra-7b devtest/leolm-llama2-7b"
declare -A fail
tracked() { [ -n "$(git ls-files "$1")" ]; }
try() { # key, publish arguments
  local k=$1; shift
  if o=$(scripts/colab/bits/publish_da17.sh "$@" 2>&1); then echo "$(date +%T) PUBLISHED $k $(echo "$o" | tail -1)" >> $L
  else fail[$k]=$(( ${fail[$k]:-0} + 1 ))
    [ ${fail[$k]} = 3 ] && echo "$(date +%T) PUBFAIL $k: $(echo "$o" | tail -3 | tr '\n' ' ' | cut -c1-300)" >> $L; fi; }
while :; do
  last=""; systemctl --user is-active -q colab-collect-$S.service || systemctl --user is-active -q colab-after-$S.service || last=1
  if ! tracked $R/step1; then
    [ "$(ls ${A%/out}/step1/dev/gemma-2-9b-it/{fp,u16,u8}/*/meta.json 2>/dev/null | wc -l)" = 6 ] && try step1 step1
  fi
  for m in $M; do
    tracked $R/$m && continue
    [ "$(ls $A/$m/{fp,u16,u8}/*/meta.json 2>/dev/null | wc -l)" = 6 ] && try $m meta ${m%/*} ${m#*/}
  done
  for p in 7b 9b 4b llama2; do
    tracked $R/power_$p.json && continue
    [ -f $A/power_$p.json ] && try power_$p power $p
  done
  git status -sb | head -1 | grep -q ahead && git push -q origin HEAD
  [ -n "$last" ] && { echo "$(date +%T) END" >> $L; exit 0; }
  sleep 600
done
