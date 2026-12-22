cd /content/tenzo
git checkout b792594862c4aa5147677ef07938246d1240c52b
export PYTHONPATH=python HF_HOME=/content/hf OUT=/content/bits
run() { python scripts/bits_measure.py --out $OUT "$@"; }
R="--levels 8,11,16,23,32 --extra noq --eager-windows 0"
for m in gemma-2-9b-it mamaylm-9b bggpt-9b; do
  run --model $m --langs eng,ukr,pol,bul,deu,ces
  echo "rc=$? $m-base" > /content/bits_markers/q1a_${m}base.done
  for s in 1 2; do run --model $m --langs eng,ukr,pol,bul $R --rot-seed $s; echo "rc=$? $m-rot$s" > /content/bits_markers/q1a_${m}rot$s.done; done
  rm -rf $HF_HOME/hub/models--*
done
echo "rc=0 q1a-all" > /content/bits_markers/q1a.done
