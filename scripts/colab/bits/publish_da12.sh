#!/bin/bash
# Order D-A12: check one model on the laptop mirror, then its six csv files and meta.json only to git (also when a gate failed:
# core's analyzer then calls the pair "not measured"). Prints no KL value.   publish_da12.sh <model> "<message>"
cd "$(dirname "$0")/../../.." || exit 3
m=$1; A=$HOME/tenzo-refs/bits-raw/_colab_da12/gguf/$m.cuda; R=results/2026-12-22_req/core_da12/gguf/$m.cuda
[ -f $A/meta.json ] || exit 4
python3 -I scripts/colab/bits/queues/da12_gates.py full $A $m; g=$?
exec 9>/tmp/tenzo-colab-scratch/git.lock; flock 9      # D-A17 commits from the same worktree
mkdir -p $R; cp $A/meta.json $A/ntrexgguf_*.csv $R/ || exit 5
[ -z "$(find $R -size +5M)" ] || { echo "a file over 5 MB"; exit 6; }
git add $R && git commit -qm "$2; gates $([ $g -eq 0 ] && echo passed || echo FAILED)" -- $R && git push -q origin HEAD; git log -1 --format=%h; git status -sb | head -1
exit $g
