cd /content/tenzo
git checkout 7639d9c9cbe2721ac7723c3b6299deff3771729a
export PYTHONPATH=python HF_HOME=/content/hf OUT=/content/bits
run() { python scripts/bits_measure.py --out $OUT "$@"; }
D="--stage ntrex --no-lstar --levels 8,11,16,23,32,64 --extra noq,q4_0"
run --model krikri-8b $D
echo "rc=$? krikri-8b" > /content/bits_markers/q2b1_krikri-8b.done
rm -rf $HF_HOME/hub/models--*
echo "rc=0 q2b1-rest-all" > /content/bits_markers/q2b1.done
