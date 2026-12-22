#!/bin/bash
# Allocation loop per the owner's permission of 22 Dec 14:42 (colab_4_anygpu.txt): rounds try A100 then L4; once
# T4_DELAY seconds have passed without either, every round also tries T4 (small-model work, never idle). On READY the
# VM is left untouched for BITS (its queue has priority; C5-B/E13-L are A100-only). G4 is never tried (no entitlement).
# One session (name c5b); sessions without READY are stopped; every attempt is logged.
cd "${REPO:-$PWD}" || exit 3
S=c5b
SP=${SP:-/tmp/tenzo-colab-scratch}; mkdir -p "$SP"
T4_DELAY=${T4_DELAY:-1800}
SLEEP=${SLEEP:-900}
n=0
try_gpu() { # $1 = GPU name; prints READY on success
  local GPU=$1 out HM=""
  n=$((n+1))
  if [ $((n%2)) -eq 0 ]; then HM="--high-mem"; fi
  echo "=== attempt $n $GPU $(date -u +%T) (t=${SECONDS}s)${HM:+ high-mem}"
  out=$(nice -n 19 colab new -s $S --gpu $GPU $HM </dev/null 2>&1 | tail -3)
  echo "$out" | cut -c1-200
  if echo "$out" | grep -q "READY"; then
    echo "=== READY $GPU $(date -u +%T)"; colab usage </dev/null 2>&1 | head -3
    bits=""
    if git fetch -q origin claude/2026-12-22-bits 2>/dev/null; then
      if git show FETCH_HEAD:results/2026-12-22_bits/COLAB_JOB.md 2>/dev/null | tail -1 | grep -q "READY"; then bits="yes"; fi
    fi
    echo "=== $GPU allocated; BITS ready: ${bits:-no} - left untouched for the agent (BITS first, C5-B only on A100 and only if BITS were not ready)"
    exit 0
  fi
  if colab sessions </dev/null 2>&1 | grep -q "$S"; then echo "=== session $S exists without READY, stopping"; colab stop -s $S </dev/null 2>&1 | tail -2; fi
}
while :; do
  try_gpu A100
  try_gpu L4
  if [ "$SECONDS" -ge "$T4_DELAY" ]; then
    try_gpu T4
  else
    echo "=== T4 window opens in $(( T4_DELAY - SECONDS ))s"
  fi
  sleep "$SLEEP"
done
