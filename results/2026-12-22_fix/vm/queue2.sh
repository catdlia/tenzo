#!/bin/bash
# second tenzo-l4 (23-24.12): F-T16 on Qwen3-1.7B and Salamandra-2B, then F-T18 on Qwen3-4B when ~/fix/big.ok exists (it needs 10 GB of the card). Restartable.
cd ~/fix; until grep -q "SETUP DONE" queue.log; do sleep 5; done; [ -f compat.pass ] || exit 1
export PYTHONPATH=$HOME/fix/tenzo/python HF_HOME=$HOME/fix/hf PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
P=~/fix/venv/bin/python; O=~/fix/out; S=tenzo/scripts
say(){ echo "$(date -u +%F_%T) $*" >> queue.log; }
low(){
  for p in 0:8 8:16; do [ -f $O/qwen3-4b/low_sens_0${p%%:*}.csv ] || $P $S/kv_alloc_low.py sens --model qwen3-4b --part $p --device cuda --threads 2 --rows 4 --out $O >> logs/low.txt 2>&1; done
  $P $S/kv_alloc_low.py plan --model qwen3-4b --out $O >> logs/low.txt 2>&1 || { say low failed; return; }
  $P $S/kv_alloc_measure.py plans --model qwen3-4b --plans $O/qwen3-4b/low_plans.json --tag low --windows 16:32 --langs eng,ukr,pol,ces --rows 4 --out $O >> logs/low.txt 2>&1; say low exit $?
}
for m in qwen3-1.7b salamandra-2b; do
  [ -f big.ok ] && [ ! -f $O/qwen3-4b/low_ntrex_ces.csv ] && low
  say $m sens start; $P $S/kv_alloc_measure.py sens --model $m --langs deu,tur,ell --rows 8 --out $O >> logs/$m.txt 2>&1; say $m sens exit $?
  bash far.sh $m
done
say F-T16 DONE
until [ -f big.ok ]; do sleep 20; done; [ -f $O/qwen3-4b/low_ntrex_ces.csv ] || low
say QUEUE2 DONE
