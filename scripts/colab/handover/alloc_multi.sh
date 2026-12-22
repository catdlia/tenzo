#!/bin/bash
# Multi-GPU allocation for the owner's permission of 22 Dec 11:34: every round tries A100, immediately after a refusal
# G4, then L4; between rounds ~15 min. On READY: A100 keeps the bits-vs-C5B decision (bits READY -> leave the VM for
# BITS-L; else start the C5-B setup tail); G4/L4 are left untouched for the agent (C5-B/E13-L are A100-only by their
# plans). Never more than one session (name c5b); sessions without READY are stopped; every attempt is logged.
cd "${REPO:-$PWD}" || exit 3
S=c5b
SP=${SP:-/tmp/tenzo-colab-scratch}; mkdir -p "$SP"
TEXTS_DIR=${TEXTS_DIR:-$HOME/tenzo-refs/datasets/flores200}
SLEEP=${SLEEP:-900}
n=0
while :; do
  for GPU in A100 G4 L4; do
    n=$((n+1))
    HM=""; if [ $((n%2)) -eq 0 ]; then HM="--high-mem"; fi
    echo "=== attempt $n $GPU $(date -u +%T) (t=${SECONDS}s)${HM:+ high-mem}"
    out=$(nice -n 19 colab new -s $S --gpu $GPU $HM </dev/null 2>&1 | tail -3)
    echo "$out" | cut -c1-200
    if echo "$out" | grep -q "READY"; then
      echo "=== READY $GPU $(date -u +%T)"; colab usage </dev/null 2>&1 | head -3
      if [ "$GPU" != A100 ]; then
        echo "=== $GPU allocated and left untouched for BITS (C5-B/E13-L are A100-only); queue 2 of COLAB_JOB.md first"
        exit 0
      fi
      bits=""
      if git fetch -q origin claude/2026-12-22-bits 2>/dev/null; then
        if git show FETCH_HEAD:results/2026-12-22_bits/COLAB_JOB.md 2>/dev/null | tail -1 | grep -q "READY"; then bits="yes"; fi
      fi
      if [ "$bits" = yes ]; then
        echo "=== BITS-L is READY: A100 allocated and left untouched for BITS (queue 1 of the owner's table); no C5-B setup started"
        exit 0
      fi
      echo "=== BITS not ready: starting the C5-B setup tail"
      colab exec -s $S --timeout 60 -f scripts/colab/handover/mkdirs.py </dev/null 2>&1 | tail -1
      colab upload scripts/colab/job_realkv_large.py /content/job_rkl.py -s $S </dev/null 2>&1 | tail -1 | cut -c1-120
      for f in windows_flores_texts.json flores11_texts.json; do colab upload $TEXTS_DIR/$f /content/texts/$f -s $S </dev/null 2>&1 | tail -1 | cut -c1-120; done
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
  done
  sleep "$SLEEP"
done
