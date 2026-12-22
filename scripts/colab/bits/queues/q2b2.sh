cd /content/tenzo
git checkout 7639d9c9cbe2721ac7723c3b6299deff3771729a
export PYTHONPATH=python HF_HOME=/content/hf OUT=/content/bits
run() { python scripts/bits_measure.py --out $OUT "$@"; }
D="--stage ntrex --no-lstar --levels 8,11,16,23,32,64 --extra noq,q4_0"
for m in mistral-7b bielik-7b leolm-7b; do
  run --model $m $D
  echo "rc=$? $m" > /content/bits_markers/q2b2_$m.done
  rm -rf $HF_HOME/hub/models--*
done
echo "rc=0 q2b2-all" > /content/bits_markers/q2b2.done
