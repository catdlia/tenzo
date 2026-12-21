#!/bin/bash
# What do the existing passes lower today? One row per op x target. Run inside the tenzo-dev container.
# Usage: scripts/lowering_probe.sh <out.csv>
OUT=${1:?out.csv}; CLI=${CLI:-/app/cmake-build-debug/tenzo-kernelc}; D=/app/results/2026-12-22_core/probe
echo "file,pipeline,triple,cpu,stage_reached,detail" > "$OUT"
for f in "$D"/*.mlir; do
  for t in "x86_64-linux-gnu haswell +avx2" "aarch64-linux-gnu cortex-a72 +neon"; do
    line=$(timeout 60 "$CLI" probe "$f" linalg $t 2>/tmp/probe.err | grep -a '^PROBE,' | cut -d, -f2-)
    [ -n "$line" ] || line="$(basename "$f"),linalg,${t%% *},,crash,$(grep -am1 -iE 'error|assert' /tmp/probe.err | tr ',\n' '  ' | cut -c1-200)"
    echo "$line" | tee -a "$OUT"
  done
done
