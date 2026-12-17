#!/bin/bash
# Interleaved A/B of the GEMV kernels in ONE binary (TENZO_GEMV=lut|i2s), ABBA order repeated: machine drift cancels.
# Usage: scripts/ab_gemv_speed.sh <out.csv> <reps> <kv> <pp> <tg>     (CSV includes the 1-min load average per run)
OUT=$1; REPS=$2; KV=$3; PP=$4; TG=$5
TENZO_BIN=${TENZO_BIN:-/app/cmake-build-debug/tenzo-inference}
MODEL_DIR=${MODEL_DIR:-/app/models/bitnet-1.58b-v2}
IDS_FILE=${IDS_FILE:-/app/results/2026-11-18_overnight/e2e_ids.txt}
echo "rep,variant,kv,pp,tg,pp_ms,tg_ms,pp_tps,tg_tps,load1" > "$OUT"
for r in $(seq 1 "$REPS"); do
  for v in lut i2s i2s lut; do
    load=$(cut -d' ' -f1 /proc/loadavg)
    if [ -n "${TENZO_EXEC_PREFIX:-}" ]; then
      line=$(${TENZO_EXEC_PREFIX} env TENZO_GEMV=$v "$TENZO_BIN" \
        -m "$MODEL_DIR" --kv-quant "$KV" -c 1024 --ids-file "$IDS_FILE" \
        --bench-pp "$PP" --bench-tg "$TG" 2>/dev/null | grep -a BENCH_FAIR)
      [ -n "$line" ] || { echo "ERROR: missing BENCH_FAIR line" >&2; exit 1; }
    else
      line=$(docker compose run --rm -e OMP_PLACES=cores -e OMP_PROC_BIND=spread -e TENZO_GEMV=$v dev "$TENZO_BIN" \
        -m "$MODEL_DIR" --kv-quant "$KV" -c 1024 --ids-file "$IDS_FILE" \
        --bench-pp "$PP" --bench-tg "$TG" 2>/dev/null | grep -a BENCH_FAIR)
    fi
    pp_ms=$(echo "$line" | grep -o 'pp_ms=[0-9.]*' | cut -d= -f2); tg_ms=$(echo "$line" | grep -o 'tg_ms=[0-9.]*' | cut -d= -f2)
    echo "$r,$v,$KV,$PP,$TG,$pp_ms,$tg_ms,$(python3 -c "print($PP/($pp_ms/1e3))"),$(python3 -c "print($TG/($tg_ms/1e3))"),$load" >> "$OUT"
  done
done
