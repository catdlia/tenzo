#!/bin/bash
# tenzo-l4: does the patch act on CUDA? Build the pinned llama.cpp twice (stock, patched) and score Qwen3-0.6B-Base, windows 0-1, eng and ukr, all layers on the card.
set -eu; cd ~/fix; P=~/fix/venv/bin/python; T=~/fix/tenzo; LL=~/fix/llama.cpp; B=~/fix/bld; O=~/fix/out_engine; mkdir -p $O
export PATH=$HOME/fix/venv/bin:/usr/local/cuda/bin:$PATH HF_HOME=$HOME/fix/hf
command -v cmake >/dev/null || python3 -m pip --python $P install -q cmake
[ -d $LL ] || git clone -q --filter=blob:none https://github.com/ggml-org/llama.cpp.git $LL
git -C $LL checkout -q -f 7b923e60af99239b876f33c192b736623ab573cf
$P -c 'import gguf, sentencepiece' 2>/dev/null || python3 -m pip --python $P install -q sentencepiece $LL/gguf-py
G=$O/../qwen3-0.6b-f16.gguf
if [ ! -f $G ]; then
  D=$($P -c 'from huggingface_hub import snapshot_download as s; print(s("Qwen/Qwen3-0.6B-Base", revision="da87bfb608c14b7cf20ba1ce41287e8de496c0cd"))' | tail -1)
  $P $LL/convert_hf_to_gguf.py $D --outtype f16 --outfile $G.tmp > $O/convert.log 2>&1; mv $G.tmp $G
fi
I=$T/results/2026-12-22_bits/ids; IDS="--ids eng=$I/ntrex_qwen_nobos_eng.ids --ids ukr=$I/ntrex_qwen_nobos_ukr.ids"
U="--config q4_0=q4_0 --config q5_0=q5_0 --config q8_0=q8_0"
score(){ $B/kv_plan_kl --model $G $IDS --windows 0:2 --skip 0 --threads 2 --ngl 99 --out $O/$1.csv "${@:2}" 2> $O/$1.log; echo "scored $1"; }
cmake -S $T/tools/llamacpp_score -B $B -DCMAKE_BUILD_TYPE=Release -DLLAMA_CPP_DIR=$LL -DGGML_CUDA=ON -DGGML_CUDA_FA_ALL_QUANTS=ON -DCMAKE_CUDA_ARCHITECTURES=89 > $O/cmake.log 2>&1
nice cmake --build $B --target kv_plan_kl -j2 >> $O/cmake.log 2>&1; echo built stock
score stock $U; score stock2 $U
git -C $LL apply $T/results/2026-12-22_fix/engine/kv_plan.patch
nice cmake --build $B --target kv_plan_kl -j2 >> $O/cmake.log 2>&1; echo built patched
score patched $U
$P - $O <<'PY'
import sys
o = sys.argv[1]; t = ["q4_0", "q5_0", "q8_0"]; n = 28
w = lambda name, rows: open(f"{o}/{name}.plan", "w").write("".join(f"{i} {k} {v}\n" for i, (k, v) in enumerate(rows)))
w("p_q5_0", [("q5_0", "q5_0")] * n); w("p_mixed", [(t[i % 3], t[(i + 1) % 3]) for i in range(n)]); w("p_k0", [("q8_0", "q4_0")] + [("q4_0", "q4_0")] * (n - 1))
PY
score plan --config q4_0=q4_0 --config q5_0=q5_0 --config p_q5_0=@$O/p_q5_0.plan --config p_mixed=@$O/p_mixed.plan --config p_k0=@$O/p_k0.plan
echo CUDA CHECK DONE
