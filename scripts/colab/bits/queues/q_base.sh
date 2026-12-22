cd /content/tenzo
git checkout 7639d9c9cbe2721ac7723c3b6299deff3771729a
export PYTHONPATH=python HF_HOME=/content/hf OUT=/content/bits
run() { python scripts/bits_measure.py --out $OUT "$@"; }
D="--stage ntrex --no-lstar --levels 8,11,16,23,32,64 --extra noq,q4_0"
run --model llama-3.1-8b $D --langs eng,ukr,deu,pol,ces,bul,tur,ell
echo "rc=$? llama-3.1-8b-base" > /content/bits_markers/q_base_llama-3.1-8b.done
rm -rf $HF_HOME/hub/models--*
echo "rc=0 q_base-all" > /content/bits_markers/q_base.done
