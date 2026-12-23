#!/bin/bash
# TPU probe retry loop, phase 2 (amendment T-A2): remaining real attempts, new slug per attempt.
set -uo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PROBE_SRC="$ROOT/scripts/tpu_probe.py"
OUT_ROOT="$ROOT/results/2026-12-22_tpu"
LOG="$OUT_ROOT/retry_log2.txt"
WORK="/tmp/opencode/tpu_retry2"
ACCELS=("Tpu1VmV38" "TpuV5E8")  # phase 1 ended with TpuV5E8 on its 5th real attempt
ATTEMPTS=5
GAP_MIN=40
DEADLINE_TS=$(date -d '2026-12-24 12:00:00' +%s)
START_TS=$(date -d '2026-12-24 00:00:00' +%s)

mkdir -p "$WORK" "$OUT_ROOT/probe_runs"
: > "$LOG"

log() {
  echo "[$(date -Is)] $*" | tee -a "$LOG"
}

log "retry loop phase 2 start: $ATTEMPTS real attempts, accelerators ${ACCELS[*]}, queued deadline 20min, gap ${GAP_MIN}min"
now=$(date +%s)
if [ "$START_TS" -gt "$now" ]; then
  log "sleeping $((START_TS - now)) s until 2026-12-24 00:00 EET"
  sleep $((START_TS - now))
fi

for k in $(seq 1 "$ATTEMPTS"); do
  if [ "$(date +%s)" -ge "$DEADLINE_TS" ]; then
    log "deadline 2026-12-24 12:00 reached before attempt $k"
    exit 2
  fi
  num=$((10 + k))
  slug="tenzo-tpu-env-$num"
  acc="${ACCELS[$(( (k - 1) % ${#ACCELS[@]} ))]}"
  dir="$WORK/$slug"
  rm -rf "$dir"
  mkdir -p "$dir"
  cp "$PROBE_SRC" "$dir/tpu_probe.py"
  cat > "$dir/kernel-metadata.json" <<EOF
{
 "id": "catdlia/$slug",
 "title": "$slug",
 "code_file": "tpu_probe.py",
 "language": "python",
 "kernel_type": "script",
 "is_private": "true",
 "enable_gpu": "false",
 "enable_tpu": "true",
 "enable_internet": "true",
 "machine_shape": "$acc",
 "dataset_sources": [],
 "competition_sources": [],
 "kernel_sources": [],
 "model_sources": []
}
EOF
  pushed=0
  while [ "$pushed" -eq 0 ] && [ "$(date +%s)" -lt "$DEADLINE_TS" ]; do
    log "attempt $num push slug=$slug accelerator=$acc"
    if kaggle kernels push -p "$dir" --accelerator "$acc" -t 1200 >>"$LOG" 2>&1; then
      pushed=1
    else
      log "attempt $num push_failed (network/CLI); retrying same attempt in 5 min"
      sleep 300
    fi
  done
  if [ "$pushed" -eq 0 ]; then
    log "attempt $num could not be pushed before deadline"
    exit 2
  fi

  started=0
  saw_queued=0
  deadline=$(( $(date +%s) + 1200 ))
  while [ "$(date +%s)" -lt "$deadline" ]; do
    st=$(kaggle kernels status "catdlia/$slug" 2>&1 | tail -n 1)
    if echo "$st" | grep -q "QUEUED"; then
      if [ "$saw_queued" -eq 0 ]; then
        log "attempt $num queued slug=$slug accelerator=$acc"
        saw_queued=1
      fi
      sleep 60
    elif echo "$st" | grep -qE "RUNNING|COMPLETE|ERROR|CANCEL"; then
      started=1
      log "attempt $num status_changed slug=$slug status=$st"
      break
    else
      log "attempt $num status_unknown slug=$slug status=$st"
      sleep 60
    fi
  done

  if [ "$started" -eq 0 ]; then
    log "attempt $num timeout_20min_queued slug=$slug accelerator=$acc; deleting own kernel"
    kaggle kernels delete "catdlia/$slug" -y >>"$LOG" 2>&1 || true
    rm -rf "$dir"
    if [ "$k" -lt "$ATTEMPTS" ]; then
      log "attempt $num sleeping ${GAP_MIN} min before next attempt"
      sleep $((GAP_MIN * 60))
    fi
    continue
  fi

  final=""
  cdeadline=$(( $(date +%s) + 1800 ))
  while [ "$(date +%s)" -lt "$cdeadline" ]; do
    st=$(kaggle kernels status "catdlia/$slug" 2>&1 | tail -n 1)
    log "attempt $num waiting slug=$slug status=$st"
    if echo "$st" | grep -qE "COMPLETE|ERROR|CANCEL"; then
      final="$st"
      break
    fi
    sleep 60
  done
  [ -z "$final" ] && final=$(kaggle kernels status "catdlia/$slug" 2>&1 | tail -n 1)
  log "attempt $num finished slug=$slug accelerator=$acc status=$final"
  outdir="$OUT_ROOT/probe_runs/$slug"
  mkdir -p "$outdir"
  kaggle kernels output "catdlia/$slug" -p "$outdir" >>"$LOG" 2>&1 || true
  log "attempt $num output_saved dir=probe_runs/$slug"
  echo "slug=$slug accelerator=$acc status=$final time=$(date -Is)" > "$OUT_ROOT/PROBE_DONE.txt"
  rm -rf "$dir"
  exit 0
done

log "all $ATTEMPTS phase-2 attempts stayed queued; stopping"
exit 2
