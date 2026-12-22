#!/bin/bash
# TPU probe retry loop (amendment T-A1): new slug per attempt, alternate documented TPU shapes,
# delete own queued kernel after 20 min, wait 30-60 min between attempts.
set -uo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PROBE_SRC="$ROOT/scripts/tpu_probe.py"
OUT_ROOT="$ROOT/results/2026-12-22_tpu"
LOG="$OUT_ROOT/retry_log.txt"
WORK="/tmp/opencode/tpu_retry"
ACCELS=("TpuV5E8" "Tpu1VmV38")
# minutes from deleting a still-queued attempt to pushing the next one
GAPS=(35 45 50 40 50 45 55 40 50)
ATTEMPTS=10

mkdir -p "$WORK" "$OUT_ROOT/probe_runs"
: > "$LOG"

log() {
  echo "[$(date -Is)] $*" | tee -a "$LOG"
}

log "retry loop start: $ATTEMPTS attempts, accelerators ${ACCELS[*]}, deadlines 20min queued / 30min running"
kaggle kernels delete catdlia/tenzo-tpu-env -y >>"$LOG" 2>&1 || true
log "removed earlier own slug catdlia/tenzo-tpu-env (if it existed)"
sleep 10

for i in $(seq 1 "$ATTEMPTS"); do
  slug="tenzo-tpu-env-$i"
  acc="${ACCELS[$(( (i - 1) % ${#ACCELS[@]} ))]}"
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
  log "attempt $i push slug=$slug accelerator=$acc"
  if ! kaggle kernels push -p "$dir" --accelerator "$acc" -t 1200 >>"$LOG" 2>&1; then
    log "attempt $i push_failed slug=$slug accelerator=$acc"
    rm -rf "$dir"
    if [ "$i" -lt "$ATTEMPTS" ]; then
      gap="${GAPS[$((i - 1))]}"
      log "attempt $i sleeping $gap min after push failure"
      sleep $((gap * 60))
    fi
    continue
  fi

  started=0
  saw_queued=0
  deadline=$(( $(date +%s) + 1200 ))
  while [ "$(date +%s)" -lt "$deadline" ]; do
    st=$(kaggle kernels status "catdlia/$slug" 2>&1 | tail -n 1)
    if echo "$st" | grep -q "QUEUED"; then
      if [ "$saw_queued" -eq 0 ]; then
        log "attempt $i queued slug=$slug accelerator=$acc"
        saw_queued=1
      fi
      sleep 60
    elif echo "$st" | grep -qE "RUNNING|COMPLETE|ERROR|CANCEL"; then
      started=1
      log "attempt $i status_changed slug=$slug status=$st"
      break
    else
      log "attempt $i status_unknown slug=$slug status=$st"
      sleep 60
    fi
  done

  if [ "$started" -eq 0 ]; then
    log "attempt $i timeout_20min_queued slug=$slug accelerator=$acc; deleting own kernel"
    kaggle kernels delete "catdlia/$slug" -y >>"$LOG" 2>&1 || true
    rm -rf "$dir"
    if [ "$i" -lt "$ATTEMPTS" ]; then
      gap="${GAPS[$((i - 1))]}"
      log "attempt $i sleeping $gap min before next attempt"
      sleep $((gap * 60))
    fi
    continue
  fi

  # kernel left the queue: wait for completion (probe runtime <= 10 min)
  final=""
  cdeadline=$(( $(date +%s) + 1800 ))
  while [ "$(date +%s)" -lt "$cdeadline" ]; do
    st=$(kaggle kernels status "catdlia/$slug" 2>&1 | tail -n 1)
    log "attempt $i waiting slug=$slug status=$st"
    if echo "$st" | grep -qE "COMPLETE|ERROR|CANCEL"; then
      final="$st"
      break
    fi
    sleep 60
  done
  [ -z "$final" ] && final=$(kaggle kernels status "catdlia/$slug" 2>&1 | tail -n 1)
  log "attempt $i finished slug=$slug accelerator=$acc status=$final"
  outdir="$OUT_ROOT/probe_runs/$slug"
  mkdir -p "$outdir"
  kaggle kernels output "catdlia/$slug" -p "$outdir" >>"$LOG" 2>&1 || true
  log "attempt $i output_saved dir=probe_runs/$slug"
  echo "slug=$slug accelerator=$acc status=$final time=$(date -Is)" > "$OUT_ROOT/PROBE_DONE.txt"
  rm -rf "$dir"
  exit 0
done

log "all $ATTEMPTS attempts stayed queued; stopping"
exit 2
