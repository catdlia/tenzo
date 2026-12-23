#!/bin/bash
# tenzo-l4: the plans of llama.cpp types inside the patched engine (CUDA), NTREX 16-31 and FLORES 0-31, eng ukr pol ces; after mix_queue.sh
cd ~/fix; P=~/fix/venv/bin/python; T=~/fix/tenzo; LL=~/fix/llama.cpp; O=~/fix/out_engine; export PATH=$HOME/fix/venv/bin:$PATH HF_HOME=$HOME/fix/hf
say(){ echo "$(date -u +%F_%T) $*" >> queue.log; }
gguf(){ [ -f $1-f16.gguf ] && return
  D=$($P -c "from huggingface_hub import snapshot_download as s; print(s('$2', revision='$3'))" | tail -1)
  nice $P $LL/convert_hf_to_gguf.py $D --outtype f16 --outfile $1-f16.tmp > $O/convert_$1.log 2>&1 && mv $1-f16.tmp $1-f16.gguf; }
gguf qwen3-1.7b Qwen/Qwen3-1.7B-Base ea980cb0a6c2ae4b936e82123acc929f1cec04c1
gguf qwen3-4b Qwen/Qwen3-4B 1cfa9a7208912126459214e8b04321603b3df60c; say gguf ready
until grep -q "MIX DONE" queue.log; do sleep 5; done
for m in qwen3-1.7b qwen3-4b qwen3-0.6b; do
  $P - out/$m/engine_plans.json $O/$m <<'PY'
import json, sys
p = json.load(open(sys.argv[1]))["*"]
for n in ("E", "K0"):
    open(f"{sys.argv[2]}_{n}.plan", "w").write("".join(f"{i} {k} {v}\n" for i, (k, v) in enumerate(zip(p[n]["K"], p[n]["V"]))))
PY
  for c in "ntrex 16:32" "flores 0:32"; do set -- $c; [ -f $O/${m}_$1.csv ] && continue; I=$T/results/2026-12-22_bits/ids; IDS=""
    for l in eng ukr pol ces; do IDS="$IDS --ids $l=$I/$1_qwen_nobos_$l.ids"; done
    ~/fix/bld/kv_plan_kl --model $m-f16.gguf $IDS --windows $2 --skip 0 --threads 2 --ngl 99 --config q4_0=q4_0 --config q5_0=q5_0 --config E=@$O/${m}_E.plan --config K0=@$O/${m}_K0.plan \
      --out $O/${m}_$1.csv 2> $O/${m}_$1.log; say $m engine-kl $1 exit $?
  done; done
say ENGINE KL DONE
