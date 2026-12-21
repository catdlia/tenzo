#!/bin/bash
# Persistent A100 allocation for the block queue of 22 Dec 2026 (owner's message of 01:05): try every ~17 min, night and day,
# no give-up horizon (the agent stops it); on READY the loop itself decides: if the BITS job is READY on
# origin/claude/2026-12-22-bits, leave the VM untouched for the agent (BITS-L runs first, owner's queue 1);
# otherwise start the C5-B setup tail of c5b_loop.sh (mkdirs, job + raw texts upload, setup, build, dl of the first model).
# Never another GPU type; sessions that exist without READY are stopped; every attempt is logged.
cd "${REPO:-$PWD}" || exit 3
S=c5b
SP=${SP:-/tmp/tenzo-colab-scratch}; mkdir -p "$SP"
TEXTS=${TEXTS:-$HOME/tenzo-refs/datasets/flores200}
SLEEP=${SLEEP:-1020}
n=0
while :; do
  n=$((n+1))
  echo "=== attempt $n $(date -u +%T) (t=${SECONDS}s)"
  HM=""; if [ $((n%2)) -eq 0 ]; then HM="--high-mem"; fi
  echo "shape: standard${HM:+ high-mem}"
  out=$(nice -n 19 colab new -s $S --gpu A100 $HM </dev/null 2>&1 | tail -3)
  echo "$out" | cut -c1-200
  if echo "$out" | grep -q "READY"; then
    echo "=== READY $(date -u +%T)"; colab usage </dev/null 2>&1 | head -3
    bits=""
    if git fetch -q origin claude/2026-12-22-bits 2>/dev/null; then
      if git show FETCH_HEAD:results/2026-12-22_bits/COLAB_JOB.md 2>/dev/null | tail -1 | grep -q "READY"; then bits="yes"; fi
    fi
    if [ "$bits" = yes ]; then
      echo "=== BITS-L is READY: session $S allocated and left untouched for BITS-L (queue 1); no C5-B setup started"
      exit 0
    fi
    echo "=== BITS not ready: starting the C5-B setup tail"
    colab exec -s $S --timeout 60 -f scripts/colab/handover/mkdirs.py </dev/null 2>&1 | tail -1
    colab upload scripts/colab/job_realkv_large.py /content/job_rkl.py -s $S </dev/null 2>&1 | tail -1 | cut -c1-120
    for f in windows_flores_texts.json flores11_texts.json; do colab upload $TEXTS/$f /content/texts/$f -s $S </dev/null 2>&1 | tail -1 | cut -c1-120; done
    OWN=$(git rev-parse HEAD)
    echo "=== setup (own commit $OWN)"
    setup=$(colab exec -s $S --timeout 900 --env STAGE=setup --env EXPECT_GPU=A100-SXM4-40GB --env OWN_COMMIT=$OWN -f scripts/colab/job_realkv_large.py </dev/null 2>&1)
    echo "$setup" | grep -E "^GPU:|^tools:|^T53 " | cut -c1-400
    if ! echo "$setup" | grep -q "GPU: NVIDIA A100-SXM4-40GB"; then
      echo "=== SETUP/GPU CHECK FAILED, stopping the VM"; echo "$setup" | tail -5 | cut -c1-300
      colab stop -s $S </dev/null 2>&1 | tail -2; colab sessions </dev/null 2>&1 | tail -2; exit 2
    fi
    echo "=== start build + download qwen2.5-14b"
    colab exec -s $S --timeout 100 --env STAGE=build -f scripts/colab/job_realkv_large.py </dev/null 2>&1 | tail -1 | cut -c1-200
    colab exec -s $S --timeout 100 --env STAGE=dl --env MODEL=qwen2.5-14b -f scripts/colab/job_realkv_large.py </dev/null 2>&1 | tail -1 | cut -c1-200
    echo "=== usage $(date -u +%T)"; colab usage </dev/null 2>&1 | head -3
    echo "=== DONE: VM $S is running (C5-B path)"; exit 0
  fi
  if colab sessions </dev/null 2>&1 | grep -q "$S"; then echo "=== session $S exists without READY, stopping"; colab stop -s $S </dev/null 2>&1 | tail -2; fi
  sleep "$SLEEP"
done
