#!/bin/bash
# G6 + PPL4 for compiler-built kernels: outputs must be byte-identical to --kernels hand and to the committed x86 reference.
# Runs inside the tenzo-dev container. Usage: scripts/gate_kernels.sh <out_dir> <g6|ppl4> [kernels ...]   (default: hand mlir:avx2 mlir:avxvnni)
set -u
OUT=${1:?out dir}; WHAT=${2:?g6|ppl4}; shift 2
KERNELS=("$@"); [ $# -gt 0 ] || KERNELS=(hand mlir:avx2 mlir:avxvnni)
BIN=${TENZO_BIN:-/app/cmake-build-debug/tenzo-inference}; MODEL=${MODEL_DIR:-/models/bitnet-1.58b-v2}
REF=/app/results/2026-12-17_rpi4/x86_reg
mkdir -p "$OUT"; CSV="$OUT/$WHAT.csv"; rc=0
[ -f "$CSV" ] || echo "gate,kv,kernels,symbol,mlir_blocks,lm_head_symbol,lm_head_rows,sha256_12,same_as_x86_reg,status" > "$CSV"
for kv in $([ "$WHAT" = g6 ] && echo ${KVS:-fp32 int8_fused tl1_fused popcount_fused ternary_rot} || echo ${KVS:-int8_fused fp32}); do
  for k in "${KERNELS[@]}"; do
    f="$OUT/${WHAT}_${kv}_${k/:/_}.txt"; log="$f.log"
    if [ "$WHAT" = g6 ]; then
      "$BIN" -p "The capital of France is" -n 24 -t 0 --rep-penalty 1.0 -m "$MODEL" --kv-quant "$kv" --kernels "$k" 2>&1 \
        | sed 's/\x1b\[[0-9;]*m//g' > "$log"
      grep -a -v '^KERNELS,' "$log" | grep -a -A3 'Output:' | grep -a -v 'Time\|Decode\|╔\|╠\|║' > "$f"; ref="$REF/g6/g6_$kv.txt"
    else
      "$BIN" -m "$MODEL" --kv-quant "$kv" -c 512 --kernels "$k" --score "$REF/windows4.ids" --score-out "$f" > "$log" 2>&1; ref="$REF/ppl4_$kv.txt"
    fi
    line=$(grep -a '^KERNELS,' "$log"); sym=$(echo "$line" | sed -n 's/.*gemv_i2s=\([^,]*\).*/\1/p'); n=$(echo "$line" | sed -n 's/.*blocks=\([0-9]*\).*/\1/p')
    lsym=$(echo "$line" | sed -n 's/.*lm_head=\([^,]*\).*/\1/p'); rows=$(echo "$line" | sed -n 's/.*rows=\([0-9]*\).*/\1/p')
    same=no; cmp -s "$f" "$ref" && same=yes
    st=PASS; [ $same = yes ] && [ -s "$f" ] || st=FAIL
    # without proof that the compiled kernel ran, an equal output proves nothing
    if [ "$k" != hand ] && { [ -z "$n" ] || [ "$n" -le 0 ] || [ "$sym" != "tenzo_gemv_i2s_${k#mlir:}" ] \
        || [ "${rows:-0}" -le 0 ] || [ "$lsym" != "tenzo_gemv_i8_${k#mlir:}" ]; }; then st=FAIL; fi
    [ $st = PASS ] || rc=1
    echo "$WHAT,$kv,$k,${sym:-hand},${n:-0},${lsym:-hand},${rows:-0},$(sha256sum < "$f" | cut -c1-12),$same,$st" | tee -a "$CSV"
  done
done
exit $rc
