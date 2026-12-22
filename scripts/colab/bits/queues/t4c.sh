cd /content/tenzo
git checkout 7639d9c9cbe2721ac7723c3b6299deff3771729a
export PYTHONPATH=python HF_HOME=/content/hf OUT=/content/bits
run() { python scripts/bits_measure.py --out $OUT "$@"; }
F="--stage flores --no-lstar --levels 8,11,16,23,32,64 --extra noq,q4_0"
for m in phi-4-mini llama-3.2-1b; do
  run --model $m $F
  echo "rc=$? $m-flores" > /content/bits_markers/t4c_$m.done
  rm -rf $HF_HOME/hub/models--*
done
echo "rc=0 t4c-all" > /content/bits_markers/t4c.done
