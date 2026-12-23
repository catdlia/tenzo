#!/bin/bash
# F-T16: far.sh MODEL...  plans chosen without Slavic languages, budget 5; needs sens_ntrex_* of all eight languages
cd ~/fix; export PYTHONPATH=$HOME/fix/tenzo/python HF_HOME=$HOME/fix/hf PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
P=~/fix/venv/bin/python; O=~/fix/out
MODELS="$*"
for m in $MODELS; do
  $P - $O/$m <<'PY' || continue
import json, pathlib, sys
sys.path.insert(0, "tenzo/scripts")
import kv_alloc_plans as P
d = pathlib.Path(sys.argv[1])
(d / "far.json").write_text(json.dumps(P.build_far({x: P.load(d / f"sens_ntrex_{x}.csv", True) for x in P.LANGS})) + "\n")
PY
  for c in "ntrex 16:32" "flores 0:32"; do set -- $c
    $P tenzo/scripts/kv_alloc_measure.py plans --model $m --plans $O/$m/far.json --tag far --corpus $1 --windows $2 --langs ukr,pol,ces,bul --rows 12 --out $O >> logs/far_$m.txt 2>&1
  done; echo "$(date -u +%F_%T) $m far exit $?" >> queue.log
done
