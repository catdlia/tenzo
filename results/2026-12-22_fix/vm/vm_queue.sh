#!/bin/bash
# fix on tenzo-l4: environment, compatibility check, then every open model; restartable, finished files are skipped
set -u; cd ~/fix; export PYTHONPATH=$HOME/fix/tenzo/python HF_HOME=$HOME/fix/hf PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
P=~/fix/venv/bin/python; O=~/fix/out; mkdir -p $O logs
say(){ echo "$(date -u +%F_%T) $*" | tee -a queue.log; }
if [ ! -f compat.pass ]; then
  say compat start
  $P tenzo/scripts/bits_measure.py --model llama-3.2-3b --langs eng,ukr --stage ntrex --no-lstar --levels 8,16,32 --extra noq --rows 5 --out ~/fix/compat > logs/compat_run.txt 2>&1; say compat run exit $?
  COMPAT_DIR=~/fix/compat $P compat_check.py > compat.txt 2>&1 && touch compat.pass; say "$(tail -1 compat.txt)"
  [ -f compat.pass ] || exit 1
fi
for m in qwen3-1.7b salamandra-2b gemma-2-2b-it granite-3.3-2b; do   # first stage: budget 5, languages of the criterion (F-T10)
  grep -q '"first_done": true' $O/$m/status.json 2>/dev/null && continue
  say $m first start
  $P tenzo/scripts/kv_alloc_run.py --model $m --first --rows ${ROWS:-12} --out $O >> logs/$m.txt 2>&1; say $m first exit $?
done
for m in llama-3.2-1b qwen3-1.7b salamandra-2b; do                    # the simple baseline of F-T12 for the models that began before it
  [ -f $O/$m/simple_flores_bul.csv ] && continue
  say $m simple start
  $P tenzo/scripts/kv_alloc_run.py --model $m --simple --rows ${ROWS:-12} --out $O >> logs/$m.txt 2>&1; say $m simple exit $?
done
for m in qwen3-1.7b qwen3-4b qwen3-0.6b; do                                       # F-T13: is the damage in the keys of layer 0 a trait of the family; plan of llama.cpp types for `long`
  [ -f $O/$m/engine.done ] && continue
  R=12; [ $m = qwen3-4b ] && R=6
  say $m engine start
  $P tenzo/scripts/kv_alloc_engine.py --model $m --sens-langs eng --test-langs eng,ukr,pol,ces --rows $R --out $O >> logs/$m.txt 2>&1 \
    && $P tenzo/scripts/kv_alloc_measure.py sens --model $m --tag sens16 --levels 16 --langs eng,ukr --rows $R --out $O >> logs/$m.txt 2>&1 && touch $O/$m/engine.done
  say $m engine exit $?
done
for mode in stop fallback; do for m in llama-3.2-1b qwen3-1.7b salamandra-2b gemma-2-2b-it granite-3.3-2b; do
  grep -q '"done": true' $O/$m/status.json 2>/dev/null && continue
  say $m $mode start
  $P tenzo/scripts/kv_alloc_run.py --model $m --on-g2-fail $mode --rows ${ROWS:-12} --out $O >> logs/$m.txt 2>&1; say $m $mode exit $?
done; done
say QUEUE DONE
