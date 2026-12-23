#!/bin/bash
# Laptop side of the Modal runs: scripts/big_chain.sh collect MODEL | run MODEL ...   (measure, fetch the files, gate and reduce, commit, and only then delete the weights from the volume)
cd "$(dirname "$0")/.."; M=~/.venvs/modal/bin/modal; PY=../untitled/.venv/bin/python; RAW=${BIG_RAW:?directory for raw npz, outside git}; export PYTHONWARNINGS=ignore
collect() {
  mkdir -p $RAW/bits $RAW/one; rm -rf "$RAW/one/$1.legacy32"
  $M volume get tenzo-big out/bits/$1.legacy32 $RAW/one --force > /dev/null 2>&1 || { echo "COLLECT FAILED $1"; return 1; }
  $M volume get tenzo-big out/spend.jsonl $RAW/ --force > /dev/null 2>&1; cp $RAW/spend.jsonl results/2026-12-23_big/spend.jsonl
  (cd scripts; ../$PY big_analyze.py reduce $RAW/one 2>&1 | grep -v frozen) | tee $RAW/gate_$1.txt | grep -E 'GATE|FAIL|skipped'
  grep -q "GATE PASS $1" $RAW/gate_$1.txt || return 1
  rm -rf "$RAW/bits/$1.legacy32"; mv $RAW/one/$1.legacy32 $RAW/bits/
  git add results/2026-12-23_big && git commit -qm "data(big): $1, NTREX, 8 languages, gate of the model passed" && git push -q && echo "COMMITTED $1"
}
case $1 in
  collect) collect $2;;
  run) shift; for m in "$@"; do
      for t in 1 2; do $M run --detach scripts/big_modal.py::measure --model $m > $RAW/m_$m.log 2>&1 && break; echo "RUN FAILED $m try $t"; grep -aE 'Error' $RAW/m_$m.log | tail -2; done
      grep -a SPEND $RAW/m_$m.log | tail -1
      collect $m && $M run scripts/big_modal.py::drop --model $m 2>&1 | grep -a '^left' || echo "KEPT WEIGHTS $m"
    done; echo "CHAIN END";;
esac
