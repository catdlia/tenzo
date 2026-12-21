#!/bin/bash
# Interleaved end-to-end A/B of --kernels in one binary (palindromic order, repeated: linear drift cancels). Runs in the container.
# Usage: scripts/ab_kernels_speed.sh <out.csv> <reps> [pp] [tg]     -> 2*reps samples per variant
set -eu
OUT=$1; REPS=$2; PP=${3:-128}; TG=${4:-128}
BIN=${TENZO_BIN:-/app/cmake-build-debug/tenzo-inference}; MODEL=${MODEL_DIR:-/models/bitnet-1.58b-v2}
echo "rep,kernels,kv,pp,tg,pp_tps,tg_tps,load1" > "$OUT"
for r in $(seq 1 "$REPS"); do
  for k in hand mlir:avx2 mlir:avxvnni mlir:avxvnni mlir:avx2 hand; do
    load=$(cut -d' ' -f1 /proc/loadavg)
    log=$("$BIN" -m "$MODEL" --kv-quant int8_fused -c 1024 --ids-file /app/results/2026-11-18_overnight/e2e_ids.txt \
          --bench-pp "$PP" --bench-tg "$TG" --kernels "$k" 2>/dev/null)
    line=$(echo "$log" | grep -a BENCH_FAIR)
    [ "$k" = hand ] || echo "$log" | grep -qa "^KERNELS,gemv_i2s=tenzo_gemv_i2s_${k#mlir:},"
    f() { echo "$line" | grep -o "$1=[0-9.]*" | cut -d= -f2; }
    echo "$r,$k,int8_fused,$PP,$TG,$(f pp_tps),$(f tg_tps),$load" >> "$OUT"
  done
done
