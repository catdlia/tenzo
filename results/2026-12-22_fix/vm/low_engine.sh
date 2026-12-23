#!/bin/bash
# F-T18: Qwen3-4B, the plan of the recipe's size against the recipe inside llama.cpp; uses the shared build of `long` (read only). Waits for the plan of queue2.sh.
cd ~/fix; W=~/long/w; T=~/fix/tenzo; O=~/fix/out_engine; mkdir -p $O; P=~/fix/venv/bin/python; export HF_HOME=$HOME/fix/hf
say(){ echo "$(date -u +%F_%T) $*" >> queue.log; }
g++ -O2 -fopenmp -std=c++17 $T/tools/llamacpp_score/kv_plan_kl.cpp -I $W/llama.cpp_plan/include -I $W/llama.cpp_plan/ggml/include -L $W/build_plan/bin -lllama -lggml -lggml-base \
  -Wl,-rpath,$W/build_plan/bin,--allow-shlib-undefined -Wno-deprecated-declarations -o kv_plan_kl || { say kv_plan_kl build failed; exit 1; }
G=qwen3-4b-f16.gguf
if [ ! -f $G ]; then
  D=$($P -c "from huggingface_hub import snapshot_download as s; print(s('Qwen/Qwen3-4B', revision='1cfa9a7208912126459214e8b04321603b3df60c'))" | tail -1)
  PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$W/llama.cpp_plan/gguf-py nice $P $W/llama.cpp_plan/convert_hf_to_gguf.py $D --outtype f16 --outfile $G.tmp > $O/convert.log 2>&1 && mv $G.tmp $G || { say gguf failed; exit 1; }
fi
say low engine ready
until grep -q "low exit 0" queue.log; do sleep 5; done
$P - out/qwen3-4b/low_plans.json $O <<'PY'
import json, sys
p = json.load(open(sys.argv[1]))["*"]
for n in ("L", "K0"):
    open(f"{sys.argv[2]}/low_{n}.plan", "w").write("".join(f"{i} {k} {v}\n" for i, (k, v) in enumerate(zip(p[n]["K"], p[n]["V"]))))
PY
I=$T/results/2026-12-22_bits/ids
for c in "ntrex 16:32" "flores 0:32"; do set -- $c; [ -f $O/qwen3-4b_low_$1.csv ] && continue; IDS=""
  for l in eng ukr pol ces; do IDS="$IDS --ids $l=$I/$1_qwen_nobos_$l.ids"; done
  ./kv_plan_kl --model $G $IDS --windows $2 --skip 0 --threads 3 --ngl 99 --config q4_0=q4_0 --config q5_0=q5_0 --config K0=@$O/low_K0.plan --config L=@$O/low_L.plan \
    --config Leng=@$T/results/2026-12-22_fix/engine/plans/qwen3-4b_low_eng.plan --out $O/qwen3-4b_low_$1.csv 2> $O/qwen3-4b_low_$1.log; say low engine $1 exit $?
done
say LOW ENGINE DONE
