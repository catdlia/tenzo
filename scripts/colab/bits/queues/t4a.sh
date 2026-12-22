cd /content/tenzo
git checkout 7639d9c9cbe2721ac7723c3b6299deff3771729a
export PYTHONPATH=python HF_HOME=/content/hf OUT=/content/bits
run() { python scripts/bits_measure.py --out $OUT "$@"; }
D="--stage ntrex --no-lstar --levels 8,11,16,23,32,64 --extra noq,q4_0"
run --model falcon3-3b $D
echo "rc=$? falcon3-3b" > /content/bits_markers/t4a_falcon3-3b.done
rm -rf $HF_HOME/hub/models--*
echo "rc=0 t4a-all" > /content/bits_markers/t4a.done
