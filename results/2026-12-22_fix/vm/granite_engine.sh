#!/bin/bash
# Granite-3.3-2B: plan of llama.cpp types (q4_0, q5_0, q8_0, at most 5.5 bits) chosen on English in the simulator, then its KL inside the patched llama.cpp (CUDA).
# Needs: a card with 16 GB, python with torch and transformers 5.14.1, cmake, nvcc. Restartable: finished files are skipped.
#   WORK=/data/fix ARCH=80 bash granite_engine.sh        ARCH: CUDA architecture (A100 80, A10G 86, L4 and L40S 89)
set -eu
WORK=${WORK:?}; ARCH=${ARCH:?}; P=${PY:-python3}; M=granite-3.3-2b; REV=c15dc681f4b2aeb4e576cdaae5434edfc17ed14d
T=$WORK/tenzo; LL=$WORK/llama.cpp; B=$WORK/bld; OUT=$WORK/out; E=$WORK/out_engine; mkdir -p $OUT $E
export HF_HOME=${HF_HOME:-$WORK/hf} PYTHONDONTWRITEBYTECODE=1
[ -d $T ] || git clone -q --filter=blob:none -b claude/2026-12-22-fix https://github.com/catdlia/tenzo.git $T
export PYTHONPATH=$T/python
$P $T/scripts/kv_alloc_engine.py --model $M --sens-langs eng --test-langs eng,ukr,pol,ces --rows 12 --out $OUT
if [ ! -d $LL ]; then
  git clone -q --filter=blob:none https://github.com/ggml-org/llama.cpp.git $LL
  git -C $LL checkout -q 7b923e60af99239b876f33c192b736623ab573cf
  git -C $LL apply $T/results/2026-12-22_fix/engine/kv_plan.patch
fi
cmake -S $T/tools/llamacpp_score -B $B -DCMAKE_BUILD_TYPE=Release -DLLAMA_CPP_DIR=$LL -DGGML_CUDA=ON -DGGML_CUDA_FA_ALL_QUANTS=ON -DCMAKE_CUDA_ARCHITECTURES=$ARCH > $E/cmake.log
cmake --build $B --target kv_plan_kl -j"$(nproc)" >> $E/cmake.log
$P -c 'import gguf, sentencepiece' 2>/dev/null || $P -m pip install -q sentencepiece $LL/gguf-py
G=$WORK/$M-f16.gguf
if [ ! -f $G ]; then
  D=$($P -c "from huggingface_hub import snapshot_download as s; print(s('ibm-granite/granite-3.3-2b-base', revision='$REV'))" | tail -1)
  $P $LL/convert_hf_to_gguf.py $D --outtype f16 --outfile $G.tmp > $E/convert.log 2>&1; mv $G.tmp $G
fi
$P - $OUT/$M/engine_plans.json $E/$M <<'PY'
import json, sys
p = json.load(open(sys.argv[1]))["*"]
for n in ("E", "K0"):
    open(f"{sys.argv[2]}_{n}.plan", "w").write("".join(f"{i} {k} {v}\n" for i, (k, v) in enumerate(zip(p[n]["K"], p[n]["V"]))))
PY
I=$T/results/2026-12-22_support/ids
SKIP=$($P -c "import json; print(0 if json.load(open('$T/results/2026-12-22_support/ids_meta.json'))['groups']['granite']['bos'] is None else 1)")
for c in "ntrex 16:32" "flores 0:32"; do set -- $c; [ -f $E/${M}_$1.csv ] && continue; IDS=""
  for l in eng ukr pol ces; do IDS="$IDS --ids $l=$I/$1_granite_$l.ids"; done
  $B/kv_plan_kl --model $G $IDS --windows $2 --skip $SKIP --threads "$(nproc)" --ngl 99 --config q4_0=q4_0 --config q5_0=q5_0 --config E=@$E/${M}_E.plan --config K0=@$E/${M}_K0.plan \
    --out $E/${M}_$1.csv 2> $E/${M}_$1.log
done
echo "GRANITE DONE: $OUT/$M/engine_* and $E/${M}_*"
