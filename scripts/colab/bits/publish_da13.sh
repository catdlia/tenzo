#!/bin/bash
# Order D-A13: check one model and stage on the laptop mirror with the gates of the VM, then csv and meta.json only to git.
# Prints no KL value.   publish_da13.sh <model> <ntrex|wmt24pp|wq> <langs> "<message>"
cd "$(dirname "$0")/../../.." || exit 3
m=$1; st=$2; langs=$3; A=${A:-~/tenzo-refs/bits-raw/_colab_da13}; sub=bits; corpus=$st; [ $st = wq ] && { sub=wq; corpus=ntrexwq; }
C=$(mktemp -d); for x in bielik-7b leolm-7b; do mkdir -p $C/$x.legacy32; git show 74e6e4d3:results/2026-12-22_support/data/$x.legacy32/windows.csv > $C/$x.legacy32/windows.csv; done
python3 -I scripts/colab/bits/queues/da13_gates.py $A/$sub $m $corpus $langs $A/bits $C; g=$?; rm -r $C; [ $g -eq 0 ] || exit 4
R=results/2026-12-22_req/${RD:-core_da13}/$sub/$m.legacy32; mkdir -p $R
for x in ${langs//,/ }; do cp $A/$sub/$m.legacy32/${corpus}_$x.csv $R/ || exit 5; done
cp $A/$sub/$m.legacy32/meta.json $R/
[ -z "$(find $R -size +5M)" ] || { echo "a file over 5 MB"; exit 6; }
git add $R && git commit -qm "$4" && git push -q origin HEAD; git log -1 --format=%h; git status -sb | head -1
