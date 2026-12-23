#!/bin/bash
# G0-G5 of PLAN.md. Resumable: a finished step leaves a mark.
. ~/tenzo/results/2026-12-23_big/vm/env.sh
step() { n=$1; shift; [ -f ~/marks/$n ] && return; echo "== $n $(date +%T)"; "$@" > ~/logs/$n.log 2>&1 && touch ~/marks/$n || { echo "FAILED $n"; tail -5 ~/logs/$n.log; }; }
cd $S
FULL="--stage ntrex --no-lstar --levels 8,11,16,23,32,64 --extra noq,q4_0"
step g0 $PY big_selftest.py --device cuda
step fetch3b $PY $V/fetch.py llama-3.2-3b
(for m in pllum-8b gemma-3-4b-pt olmo-2-1b; do step fetch_$m $PY $V/fetch.py $m; done) &
step g1 $PY bits_measure.py --model llama-3.2-3b --langs eng,ukr --stage ntrex --no-lstar --levels 8,16,32 --extra noq --out ~/out/compat
step g2a $PY bits_measure.py --model llama-3.2-3b --langs eng,ukr $FULL --max-windows 4 --out ~/out/g2_plain
BIG_WEIGHTS_GB=3 step g2b $PY big_measure.py --model llama-3.2-3b --langs eng,ukr $FULL --max-windows 4 --out ~/out/g2_stream
wait4() { for i in $(seq 240); do [ -f ~/marks/$1 ] && return; sleep 5; done; echo "no $1 in 20 min"; }
wait4 fetch_gemma-3-4b-pt; BIG_WEIGHTS_GB=4 step g4 $PY big_measure.py --model gemma-3-4b-pt --langs eng,ukr $FULL --out ~/out/g4
wait4 fetch_olmo-2-1b; step g5 $PY big_measure.py --model olmo-2-1b --langs eng,ukr,ell $FULL --out ~/out/g5
wait4 fetch_pllum-8b; BIG_WEIGHTS_GB=8 step g3 $PY big_measure.py --model pllum-8b --langs eng,ukr,pol $FULL --out ~/out/g3
$PY $S/big_gates.py ~/out > ~/logs/gates.txt && [ -f ~/marks/g0 ] && touch ~/marks/gates_ok; cat ~/logs/gates.txt
