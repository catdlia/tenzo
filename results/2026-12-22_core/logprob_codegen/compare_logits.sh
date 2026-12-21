#!/bin/bash
# Raw float32 logits of the four variants at two positions where the printed log-probabilities had differed. Run in the container.
# BASE = tenzo-inference built from commit 9680d63 (before any engine change of this block).
set -eu; cd /app/cmake-build-debug; BASE=${BASE:-./tenzo-inference.base}; T=$(mktemp -d)
R=/app/results/2026-12-17_rpi4/x86_reg/windows4.ids; O=/app/results/2026-12-22_core/logprob_codegen/logits_sha256.csv
echo "window,prefix_tokens,variant,sha256_16" > $O
for wn in "1 174" "4 236"; do set -- $wn; sed -n "$1p" $R | cut -d' ' -f1-$2 > $T/ids
  for v in base hand mlir:avx2 mlir:avxvnni; do
    b="./tenzo-inference --kernels $v"; [ $v != base ] || b=$BASE
    $b -m /models/bitnet-1.58b-v2 --kv-quant int8_fused -c 512 --ids-file $T/ids --greedy-steps 1 --dump-prefix $T/x > /dev/null 2>&1
    echo "$1,$2,$v,$(sha256sum < $T/x.logits.f32 | cut -c1-16)" >> $O
  done
done; cat $O
