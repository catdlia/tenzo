cd /content/tenzo
git checkout 7639d9c9cbe2721ac7723c3b6299deff3771729a
export PYTHONPATH=python HF_HOME=/content/hf OUT=/content/bits
run() { python scripts/bits_measure.py --out $OUT "$@"; }
R="--stage ntrex --no-lstar --levels 8,11,16,23,32,64 --extra noq,q4_0 --eager-windows 0"
for m in granite-3.3-2b phi-4-mini salamandra-2b; do
  for s in 1 2; do
    run --model $m $R --rot-seed $s
    echo "rc=$? $m-rot$s" > /content/bits_markers/t4b_${m}rot$s.done
  done
  rm -rf $HF_HOME/hub/models--*
done
echo "rc=0 t4b-all" > /content/bits_markers/t4b.done
