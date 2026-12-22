cd /content/tenzo
git checkout 7639d9c9cbe2721ac7723c3b6299deff3771729a
export PYTHONPATH=python HF_HOME=/content/hf OUT=/content/bits
run() { python scripts/bits_measure.py --out $OUT "$@"; }
D="--stage ntrex --no-lstar --levels 8,11,16,23,32,64 --extra noq,q4_0"
run --model meltemi-7b $D
echo "rc=$? meltemi-7b" > /content/bits_markers/q2b3_meltemi-7b.done
rm -rf $HF_HOME/hub/models--*
echo "rc=0 q2b3-all" > /content/bits_markers/q2b3.done
