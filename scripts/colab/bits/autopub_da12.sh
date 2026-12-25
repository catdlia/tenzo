#!/bin/bash
# D-A12: publishes each finished model by itself (checks on the laptop copy first). Looks every 10 min; ends after one last pass
# when the session's collector and allocation are gone. Log /tmp/tenzo-colab-scratch/autopub.log: PUBLISHED, GATEFAIL,
# MILESTONE ALL (six models), PUBFAIL after 3 failed passes, END.   autopub_da12.sh <session>
cd "$(dirname "$0")/../../.." || exit 3
S=$1; A=$HOME/tenzo-refs/bits-raw/_colab_da12/gguf; L=/tmp/tenzo-colab-scratch/autopub.log; mkdir -p "$(dirname $L)"
M="bggpt-9b mamaylm-9b bielik-7b leolm-7b bggpt-4b mamaylm-4b"
declare -A fail
done_() { git ls-files --error-unmatch results/2026-12-22_req/core_da12/gguf/$1.cuda/meta.json >/dev/null 2>&1; }
while :; do
  last=""; systemctl --user is-active -q colab-collect-$S.service || systemctl --user is-active -q colab-after-$S.service || last=1
  for m in $M; do
    done_ $m && continue
    [ -f $A/$m.cuda/meta.json ] && [ "$(ls $A/$m.cuda/ntrexgguf_*.csv 2>/dev/null | wc -l)" = 6 ] || continue
    r=$(scripts/colab/bits/publish_da12.sh $m "data(bits-colab): order D-A12, $m in Q4_K_M, NTREX, 6 languages, one Colab A100, 1a0dc533" 2>&1); g=$?
    if done_ $m; then echo "$(date +%T) PUBLISHED $m $(git log -1 --format=%h) $(echo "$r" | grep -a DA12GATE | tail -1 | cut -c1-200)" >> $L
      [ $g -eq 0 ] || echo "$(date +%T) GATEFAIL $m" >> $L
    else fail[$m]=$(( ${fail[$m]:-0} + 1 ))
      [ ${fail[$m]} = 3 ] && echo "$(date +%T) PUBFAIL $m: $(echo "$r" | tail -3 | tr '\n' ' ' | cut -c1-300)" >> $L; fi
  done
  git status -sb | head -1 | grep -q ahead && git push -q origin HEAD
  all=1; for m in $M; do done_ $m || all=""; done
  [ -n "$all" ] && ! grep -q "MILESTONE ALL" $L && echo "$(date +%T) MILESTONE ALL" >> $L
  [ -n "$last" ] && { echo "$(date +%T) END" >> $L; exit 0; }
  sleep 600
done
