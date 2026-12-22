cd /content/tenzo
git checkout 7639d9c9cbe2721ac7723c3b6299deff3771729a
export PYTHONPATH=python HF_HOME=/content/hf OUT=/content/bits
run() { python scripts/bits_measure.py --out $OUT "$@"; }
D="--stage ntrex --no-lstar --levels 8,11,16,23,32,64 --extra noq,q4_0"
for m in gemma-2-9b-it mamaylm-9b bggpt-9b; do
  run --model $m $D --langs eng,ukr,deu,pol,ces,bul,tur,ell
  echo "rc=$? $m-base" > /content/bits_markers/q9b_${m}base.done
  run --model $m --stage ntrex --no-lstar --langs eng,ukr,deu,pol,ces,bul,tur,ell --levels 8,11,16,23,32,64 --extra noq,q4_0 --eager-windows 0 --rot-seed 1
  echo "rc=$? $m-rot1" > /content/bits_markers/q9b_${m}rot1.done
  rm -rf $HF_HOME/hub/models--*
done
echo "rc=0 q9b-all" > /content/bits_markers/q9b.done
