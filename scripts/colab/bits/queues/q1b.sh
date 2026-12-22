cd /content/tenzo
git checkout b792594862c4aa5147677ef07938246d1240c52b
export PYTHONPATH=python HF_HOME=/content/hf OUT=/content/bits
run() { python scripts/bits_measure.py --out $OUT "$@"; }
R="--levels 8,11,16,23,32 --extra noq --eager-windows 0"
for m in llama-3.1-8b eurollm-9b-it qwen3-8b; do
  S=flores,ntrex,flores48
  run --model $m --langs eng,ukr,deu,pol,ces --stage $S
  echo "rc=$? $m-base" > /content/bits_markers/q1b_${m}base.done
  for s in 1 2; do run --model $m --langs eng,ukr --stage $S $R --rot-seed $s; echo "rc=$? $m-rot$s" > /content/bits_markers/q1b_${m}rot$s.done; done
  rm -rf $HF_HOME/hub/models--*
done
for m in gemma-3-12b-pt qwen3-14b; do
  S=flores,ntrex
  run --model $m --langs eng,ukr,deu,pol,ces --stage $S --rows 9
  echo "rc=$? $m-base" > /content/bits_markers/q1b_${m}base.done
  for s in 1 2; do run --model $m --langs eng,ukr --stage $S $R --rot-seed $s --rows 9; echo "rc=$? $m-rot$s" > /content/bits_markers/q1b_${m}rot$s.done; done
  rm -rf $HF_HOME/hub/models--*
done
echo "rc=0 q1b-all" > /content/bits_markers/q1b.done
