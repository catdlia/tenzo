#!/bin/bash
# Detached gated runner for Amendment A3 (d=16384 q8_0/q4_0 <-> q4_0/q4_0 ABBA with LLAMA_ATTN_ROT_DISABLE=1 on rpi4).
set -euo pipefail

BASE="$HOME/tenzo-bench"
WORK_DIR="$BASE/pi_llamacpp_a3"
OUT_DIR="$BASE/results/pi_llamacpp_a3"
LOCK_FILE="$BASE/.pi_llamacpp_a3.lock"
BENCH="$BASE/llama.cpp/build/bin/llama-bench"
MODEL="$BASE/gguf/qwen2.5-1.5b-instruct-q8_0.gguf"
EXPECTED_COMMIT="7b923e60af99239b876f33c192b736623ab573cf"
EXPECTED_SHA256="d7efb072e7724d25048a4fda0a3e10b04bdef5d06b1403a1c93bd9f1240a63c8"

mkdir -p "$OUT_DIR" "$OUT_DIR/raw"

exec 9>"$LOCK_FILE"
if ! flock -n 9; then
  echo "[$(date -Is)] pi_llamacpp_a3 already running; exiting"
  exit 0
fi
echo "$$" > "$OUT_DIR/PID_A3"

# Verify identical build commit & GGUF sha256 before running any timed item
ACTUAL_COMMIT="$(git -C "$BASE/llama.cpp" rev-parse HEAD)"
if [ "$ACTUAL_COMMIT" != "$EXPECTED_COMMIT" ]; then
  echo "[$(date -Is)] ERROR: llama.cpp commit mismatch: $ACTUAL_COMMIT != $EXPECTED_COMMIT" >&2
  exit 1
fi
ACTUAL_SHA256="$(sha256sum "$MODEL" | awk '{print $1}')"
if [ "$ACTUAL_SHA256" != "$EXPECTED_SHA256" ]; then
  echo "[$(date -Is)] ERROR: GGUF sha256 mismatch: $ACTUAL_SHA256 != $EXPECTED_SHA256" >&2
  exit 1
fi
echo "[$(date -Is)] verified commit=$ACTUAL_COMMIT sha256=$ACTUAL_SHA256"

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

# Brief warm-up / page-cache prime (untimed, rotation disabled to match A3 env)
LLAMA_ATTN_ROT_DISABLE=1 taskset -c 0-3 "$BENCH" \
  -m "$MODEL" \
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
  --max-attempts 2 \
  --forbidden-regex "^(Runner\.Listener|Runner\.Worker|apt|apt-get|dpkg|unattended-upgr|firefox|chromium)" \
  --out "$OUT_DIR" \
  --queue-file "$WORK_DIR/queue_a3.sh" || true

echo "[$(date -Is)] pi_llamacpp_a3 runner finished (STATUS=$(cat "$OUT_DIR/STATUS" 2>/dev/null || echo unknown))"
