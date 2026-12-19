#!/bin/bash
# Laptop queue of the T54 bridge (B-A5 item 5: OLMo-2-1B engine on/off + determinism; B-A6: Qwen2.5-0.5B E13 grid C). One heavy process at a time.
# Derived from the queue that ran on 19.12 (queue_laptop.sh / queue_laptop3.sh of the session scratchpad); `bash -n` checked; the skip-if-done guards are new.
# Usage: SCRATCH=/some/dir scripts/ggmlbridge_laptop_queue.sh [olmo|qwen|all]   (needs ~/tenzo-refs/{llama.cpp,hf/olmo-2-1b,hf/qwen2.5-0.5b,llamacpp-build-cpu,gguf})
# SCRATCH/texts/{olmo2_texts.json,ggmlbridge_flores8_texts.json} are the raw window texts (NOT in git): make them with scripts/ggmlbridge_make_ids.py --texts-out.
# B-A5 item 5 (OLMo-2-1B engine, rotation on/off) and B-A6 (Qwen2.5-0.5B, E13 grid C) on the laptop CPU; one heavy process at a time.
SP=${SCRATCH:?set SCRATCH to a directory outside the repository (it holds texts/, logs)}
R=$(cd "$(dirname "$0")/.." && pwd)
H=$HOME/tenzo-refs
LL=$H/llama.cpp
B=$H/llamacpp-build-cpu
G=$HOME/tenzo-refs/gguf
RES=$R/results/2026-12-19_ggmlbridge
PY=$R/.venv/bin/python
export PYTHONDONTWRITEBYTECODE=1
LOG=$SP/queue_laptop.log; WHAT=${1:-all}
say() { echo "[$(date +%T)] $*" >> $LOG; }
guard() {  # $1 = MemoryMax in GB: wait until MemAvailable >= MemoryMax + 2 GB and the battery is not low
  while true; do
    av=$(awk '/MemAvailable/ {printf "%d", $2/1048576}' /proc/meminfo)
    bs=$(cat /sys/class/power_supply/BAT*/status 2>/dev/null | head -1); bc=$(cat /sys/class/power_supply/BAT*/capacity 2>/dev/null | head -1)
    if [ "$av" -ge $(( $1 + 2 )) ] && ! { [ "$bs" = "Discharging" ] && [ "${bc:-100}" -lt 25 ]; }; then return; fi
    say "guard: MemAvailable ${av} GB (need $(( $1 + 2 ))), battery ${bs} ${bc}% - waiting"; sleep 60
  done
}
run() {  # run MEM_GB cmd... : under a systemd scope with a memory cap, nice
  m=$1; shift; guard $m
  systemd-run --user --scope -q -p MemoryMax=${m}G -p MemorySwapMax=0 nice -n 5 "$@"
}
IDS=$RES/ids; H3=$R/results/2026-11-24_agent2/H3
IDS=$RES/ids; H3=$R/results/2026-11-24_agent2/H3
say "queue start ($WHAT)"
if [ $WHAT = olmo ] || [ $WHAT = all ]; then
# ---------------------------------------------------------------- OLMo-2-1B (B-A5 item 5)
if [ ! -f $G/olmo-2-1b-q8_0.gguf ]; then
  say "convert olmo-2-1b"; run 3 env PYTHONPATH=$LL/gguf-py $PY $LL/convert_hf_to_gguf.py $H/hf/olmo-2-1b --outtype q8_0 --outfile $G/olmo-2-1b-q8_0.gguf > $SP/convert_olmo.log 2>&1; say "convert olmo rc=$?"
fi
mkdir -p $RES/validation
say "V1 olmo"; run 3 $PY $R/scripts/realkv_v1_tokens.py --gguf $G/olmo-2-1b-q8_0.gguf --tokenizer $H/hf/olmo-2-1b/tokenizer.json --bos 100257 --tok-bin $B/llamacpp_tok \
   --texts $SP/texts/olmo2_texts.json --text-key '{lang}_text' --hf-vocab-rows 100352 --scratch $SP/v1_olmo --ids en=$IDS/flores32_olmo2_en.ids --ids uk=$IDS/flores32_olmo2_uk.ids \
   --out $RES/validation/v1_olmo-2-1b_flores32.json > $SP/v1_olmo.log 2>&1; say "V1 olmo rc=$?"
KV="f16/f16,q4_0/f16,f16/q4_0,q4_0/q4_0,q8_0/q8_0"
for mode in on off; do
  d=$RES/engine_olmo2/olmo-2-1b.cpu.q8_0; envv=""
  if [ $mode = off ]; then d=$d.norot; envv="LLAMA_ATTN_ROT_DISABLE=1"; fi
  mkdir -p $d; [ -f $d/q8_0_q8_0_uk.txt ] && { say "olmo engine rot=$mode already complete"; continue; }; say "olmo engine rot=$mode start"
  run 3 env $envv $B/llamacpp_score --model $G/olmo-2-1b-q8_0.gguf --name olmo-2-1b --ids en=$IDS/flores32_olmo2_en.ids --ids uk=$IDS/flores32_olmo2_uk.ids \
      --kv $KV --threads 6 --wtype Q8_0 --backend cpu --out $d > $d/run.log 2>&1; say "olmo engine rot=$mode rc=$?"
done
d=$RES/engine_olmo2/olmo-2-1b.cpu.q8_0.det; mkdir -p $d; say "olmo determinism repeat"
run 3 $B/llamacpp_score --model $G/olmo-2-1b-q8_0.gguf --name olmo-2-1b --ids en=$IDS/flores32_olmo2_en.ids --ids uk=$IDS/flores32_olmo2_uk.ids \
    --kv f16/f16,q4_0/q4_0 --threads 6 --wtype Q8_0 --backend cpu --max-windows 8 --out $d > $d/run.log 2>&1; say "olmo det rc=$?"
fi
if [ $WHAT = qwen ] || [ $WHAT = all ]; then
# ---------------------------------------------------------------- Qwen2.5-0.5B (B-A6)
Q=qwen2.5-0.5b
if [ ! -f $G/$Q-q8_0.gguf ]; then
  say "convert $Q"; run 3 env PYTHONPATH=$LL/gguf-py $PY $LL/convert_hf_to_gguf.py $H/hf/qwen2.5-0.5b --outtype q8_0 --outfile $G/$Q-q8_0.gguf > $SP/convert_q05.log 2>&1; say "convert $Q rc=$?"
fi
say "V1 $Q"; run 3 $PY $R/scripts/realkv_v1_tokens.py --gguf $G/$Q-q8_0.gguf --tokenizer $H/hf/qwen2.5-0.5b/tokenizer.json --bos 151643 --tok-bin $B/llamacpp_tok \
   --texts $SP/texts/ggmlbridge_flores8_texts.json --text-key '{lang}_text' --hf-vocab-rows 151936 --scratch $SP/v1_q05 \
   --ids en=$H3/flores_qwen_en.ids --ids uk=$H3/flores_qwen_uk.ids $(for l in de bg pl cs tr el; do echo --ids $l=$IDS/flores32_qwen_$l.ids; done) \
   --out $RES/validation/v1_${Q}_flores32x8.json > $SP/v1_q05.log 2>&1; say "V1 $Q rc=$?"
# HF reference of V2-lite (E13 section 4, B-A6 item 4e): tenzo.kv regime fp32, CPU, windows 0-1 EN/UK, base only
d=$RES/e13_s/$Q.cpu.q8_0/hfref_fp32; mkdir -p $d; say "$Q HF fp32 reference"
run 3 env PYTHONPATH=$R/python $PY -m tenzo.kv.cli --model $H/hf/qwen2.5-0.5b --name $Q --device cpu --dtype fp32 --schemes fp --ids en=$H3/flores_qwen_en.ids --ids uk=$H3/flores_qwen_uk.ids --max-windows 2 --out $d --local-files-only > $d/run.log 2>&1; say "$Q hfref rc=$?"
M7="--ids en=$H3/flores_qwen_en.ids --ids de=$IDS/flores32_qwen_de.ids --ids uk=$H3/flores_qwen_uk.ids --ids bg=$IDS/flores32_qwen_bg.ids --ids pl=$IDS/flores32_qwen_pl.ids --ids cs=$IDS/flores32_qwen_cs.ids --ids tr=$IDS/flores32_qwen_tr.ids"
EL="--ids en=$H3/flores_qwen_en.ids --ids el=$IDS/flores32_qwen_el.ids"
KVC="f16/f16,q8_0/q8_0,q8_0/q4_0,q4_0/f16,f16/q4_0,q4_0/q4_0"
# config-major order (so that a stop at any time leaves complete on/off pairs): per group, the base of both modes first, then every quantized configuration in on, off
CFGS="q4_0/f16 q4_0/q4_0 f16/q4_0 q8_0/q4_0 q8_0/q8_0"
for grp in main7 el; do
  ids=$M7; [ $grp = el ] && ids=$EL
  for cfg in f16/f16 $CFGS; do
    for mode in on off; do
      envv=""; [ $mode = off ] && envv="LLAMA_ATTN_ROT_DISABLE=1"
      d=$RES/e13_s/$Q.cpu.q8_0/$mode/$grp; mkdir -p $d; tag=${cfg//\//_}
      last=tr; [ $grp = el ] && last=el
      [ -f $d/${tag}_$last.txt ] && { say "$Q rot=$mode $grp $cfg already complete"; continue; }
      say "$Q rot=$mode $grp $cfg start"
      run 2 env $envv $B/llamacpp_score --model $G/$Q-q8_0.gguf --name $Q $ids --kv $cfg --threads 6 --wtype Q8_0 --backend cpu --out $d > $d/run_$tag.log 2>&1; say "$Q rot=$mode $grp $cfg rc=$?"
    done
  done
done
d=$RES/e13_s/$Q.cpu.q8_0/det; mkdir -p $d; say "$Q determinism repeat"
run 2 $B/llamacpp_score --model $G/$Q-q8_0.gguf --name $Q --ids en=$H3/flores_qwen_en.ids --ids uk=$H3/flores_qwen_uk.ids --kv f16/f16 --threads 6 --wtype Q8_0 --backend cpu --max-windows 2 --out $d > $d/run.log 2>&1; say "$Q det rc=$?"

fi
say "queue done ($WHAT)"
