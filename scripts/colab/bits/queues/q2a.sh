cd /content/tenzo
git checkout 7639d9c9cbe2721ac7723c3b6299deff3771729a
export PYTHONPATH=python HF_HOME=/content/hf OUT=/content/bits
run() { python scripts/bits_measure.py --out $OUT "$@"; }
D="--stage ntrex --no-lstar --levels 8,11,16,23,32,64 --extra noq,q4_0"
for m in gemma-2-9b-it mamaylm-9b bggpt-9b; do
  run --model $m $D --langs tur,ell
  echo "rc=$? $m-turell" > /content/bits_markers/q2a_${m}turell.done
  rm -rf $HF_HOME/hub/models--*
done
run --model llama-3.1-8b $D --langs bul,tur,ell
echo "rc=$? llama-3.1-8b-bulturell" > /content/bits_markers/q2a_llama-3.1-8b.done
rm -rf $HF_HOME/hub/models--*
echo "rc=0 q2a-all" > /content/bits_markers/q2a.done
