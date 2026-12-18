#!/bin/bash
# Detached gated runner for A1 (llama.cpp KV-type speed & RSS on rpi4).
set -euo pipefail

BASE="$HOME/tenzo-bench"
WORK_DIR="$BASE/pi_llamacpp"
OUT_DIR="$BASE/results/pi_llamacpp"
LOCK_FILE="$BASE/.pi_llamacpp.lock"
mkdir -p "$OUT_DIR" "$OUT_DIR/raw" "$OUT_DIR/rss"

exec 9>"$LOCK_FILE"
if ! flock -n 9; then
  echo "[$(date -Is)] pi_llamacpp already running; exiting"
  exit 0
fi
echo "$$" > "$OUT_DIR/PID"

# Resolve dedicated session/unit cgroup for foreign-CPU isolation
CG_REL="$(cut -d: -f3 /proc/self/cgroup | head -n 1)"
CGROUP_PATH="/sys/fs/cgroup${CG_REL}"
cgrp_args=()
if [ -r "$CGROUP_PATH/cpu.stat" ]; then
  cgrp_args=(--cgroup-path "$CGROUP_PATH")
  echo "[$(date -Is)] using cgroup=$CGROUP_PATH"
else
  echo "[$(date -Is)] WARNING: cgroup cpu.stat not readable at $CGROUP_PATH"
fi

# Brief warm-up / page-cache prime (untimed)
taskset -c 0-3 "$BASE/llama.cpp/build/bin/llama-bench" \
  -m "$BASE/gguf/qwen2.5-1.5b-instruct-q8_0.gguf" \
  -t 4 -fa 1 -ctk f16 -ctv f16 -p 16 -n 8 -d 0 -r 1 -o json \
  > /dev/null 2>&1 || true
sleep 15

bash "$BASE/src/scripts/b1_idle_runner.sh" \
  --pin-cpus 0-3 \
  --foreign-mode proc \
  "${cgrp_args[@]}" \
  --thermal-gate rpi \
  --expected-max-mhz 2147.5 \
  --foreign-threshold 0.05 \
  --sample-sec 5 \
  --consec 4 \
  --consec-next 2 \
  --interval 15 \
  --load-threshold 1.0 \
  --forbidden-regex "^(Runner\.Listener|Runner\.Worker|apt|apt-get|dpkg|unattended-upgr|firefox|chromium)" \
  --out "$OUT_DIR" \
  --queue-file "$WORK_DIR/queue.sh" || true

# Dedicated separate Peak RSS & KV buffer pass across all 7 configs at d=16384
echo "[$(date -Is)] starting separate d=16384 RSS pass"
bash "$WORK_DIR/run_rss_pass.sh" > "$OUT_DIR/rss/rss_pass.log" 2>&1 || true
echo "[$(date -Is)] pi_llamacpp runner finished (STATUS=$(cat "$OUT_DIR/STATUS" 2>/dev/null || echo unknown))"
