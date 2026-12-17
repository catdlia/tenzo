#!/bin/bash
# Interleaved A/B (ABBA x reps) of --prefill sequential vs batched in the same binary; CSV with the 1-min load average per run.
# Usage: scripts/ab_prefill_speed.sh <out.csv> <reps> <kv> <pp> [chunk]
OUT=$1; REPS=$2; KV=$3; PP=$4; CH=${5:-32}
TENZO_BIN=${TENZO_BIN:-/app/cmake-build-debug/tenzo-inference}
MODEL_DIR=${MODEL_DIR:-/app/models/bitnet-1.58b-v2}
IDS_FILE=${IDS_FILE:-/app/results/2026-11-18_overnight/e2e_ids.txt}
echo "rep,variant,kv,pp,chunk,pp_ms,pp_tps,tg_tps,load1" > "$OUT"
for r in $(seq 1 "$REPS"); do
  for v in sequential batched batched sequential; do
    load=$(cut -d' ' -f1 /proc/loadavg)
    if [ -n "${TENZO_EXEC_PREFIX:-}" ]; then
      line=$(${TENZO_EXEC_PREFIX} "$TENZO_BIN" \
        -m "$MODEL_DIR" --kv-quant "$KV" -c 1024 --ids-file "$IDS_FILE" \
        --bench-pp "$PP" --bench-tg 16 --prefill $v --prefill-chunk $CH 2>/dev/null | grep -a BENCH_FAIR)
      [ -n "$line" ] || { echo "ERROR: missing BENCH_FAIR line" >&2; exit 1; }
    else
      line=$(docker compose run --rm -e OMP_PLACES=cores -e OMP_PROC_BIND=spread dev "$TENZO_BIN" \
        -m "$MODEL_DIR" --kv-quant "$KV" -c 1024 --ids-file "$IDS_FILE" \
        --bench-pp "$PP" --bench-tg 16 --prefill $v --prefill-chunk $CH 2>/dev/null | grep -a BENCH_FAIR)
    fi
    ppms=$(echo "$line" | grep -o 'pp_ms=[0-9.]*' | cut -d= -f2); pptps=$(echo "$line" | grep -o 'pp_tps=[0-9.]*' | cut -d= -f2); tgtps=$(echo "$line" | grep -o 'tg_tps=[0-9.]*' | cut -d= -f2)
    echo "$r,$v,$KV,$PP,$CH,$ppms,$pptps,$tgtps,$load" >> "$OUT"
  done
done
