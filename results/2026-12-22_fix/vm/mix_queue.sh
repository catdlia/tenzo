#!/bin/bash
# F-T15 on tenzo-l4: plans chosen on a mixture of languages, equal calibration volume; budget 5
cd ~/fix; export PYTHONPATH=$HOME/fix/tenzo/python HF_HOME=$HOME/fix/hf PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
P=~/fix/venv/bin/python; O=~/fix/out
say(){ echo "$(date -u +%F_%T) $*" >> queue.log; }
for m in llama-3.2-1b qwen3-1.7b salamandra-2b gemma-2-2b-it granite-3.3-2b; do
  say $m mix start
  $P - $O/$m <<'PY' || continue
import json, pathlib, sys
sys.path.insert(0, "tenzo/scripts")
import kv_alloc_plans as P
d = pathlib.Path(sys.argv[1])
(d / "mix.json").write_text(json.dumps(P.build_mix({x: P.load(d / f"sens_ntrex_{x}.csv", True) for x in P.FIRST})) + "\n")
PY
  for c in "ntrex 16:32" "flores 0:32"; do set -- $c
    $P tenzo/scripts/kv_alloc_measure.py plans --model $m --plans $O/$m/mix.json --tag mix --corpus $1 --windows $2 --langs ukr,pol,ces,bul --rows 12 --out $O >> logs/$m.txt 2>&1
  done; say $m mix exit $?
done
say MIX DONE
