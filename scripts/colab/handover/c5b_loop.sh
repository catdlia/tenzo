#!/bin/bash
# C5-B: allocate an A100-SXM4-40GB (never another GPU), upload the job and the raw texts, setup, start the CUDA build and the download of the first model.
cd "${REPO:-/home/illia/CLionProjects/tenzo-colab}" || exit 3
S=c5b
SP=${SP:-/tmp/tenzo-colab-scratch}; mkdir -p "$SP"; TEXTS=${TEXTS:-$HOME/tenzo-refs/datasets/flores200}
OWN=$(git rev-parse HEAD)
LIMIT=10800
while [ "$SECONDS" -lt "$LIMIT" ]; do
  n=$((n+1))
  echo "=== attempt $n $(date -u +%T) (t=${SECONDS}s)"
  HM=""; if [ $((n%2)) -eq 0 ]; then HM="--high-mem"; fi
  echo "shape: standard${HM:+ high-mem}"
  out=$(nice -n 19 colab new -s $S --gpu A100 $HM </dev/null 2>&1 | tail -3)
  echo "$out" | cut -c1-200
  if echo "$out" | grep -q "READY"; then
    echo "=== READY $(date -u +%T)"; colab usage </dev/null 2>&1 | head -3
    colab exec -s $S --timeout 60 -f scripts/colab/handover/mkdirs.py </dev/null 2>&1 | tail -1
    colab upload scripts/colab/job_realkv_large.py /content/job_rkl.py -s $S </dev/null 2>&1 | tail -1 | cut -c1-120
    for f in windows_flores_texts.json flores11_texts.json; do colab upload $TEXTS/$f /content/texts/$f -s $S </dev/null 2>&1 | tail -1 | cut -c1-120; done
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
    echo "=== DONE: VM $S is running"; exit 0
  fi
  if colab sessions </dev/null 2>&1 | grep -q "$S"; then echo "=== session $S exists without READY, stopping"; colab stop -s $S </dev/null 2>&1 | tail -2; fi
  sleep 120
done
echo "=== GAVE UP after ${SECONDS}s, $n attempts $(date -u +%T)"
exit 1
