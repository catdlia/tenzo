#!/bin/bash
# usage: c5b_model.sh MODEL E13L(yes|no) NEXT(model|none)
# One model on the running VM c5b: (download already done or started) -> C5-B grid (ROT=off, GGUF kept if E13-L follows) -> E13-L grid -> pack -> download -> sha256.
# The download of NEXT is started at once so that it overlaps with the conversion / scoring of MODEL.
cd "${REPO:-/home/illia/CLionProjects/tenzo-colab}" || exit 3
M=$1; E13=$2; NEXT=$3; S=c5b; SP=${SP:-/tmp/tenzo-colab-scratch}; mkdir -p "$SP"; JOB=scripts/colab/job_realkv_large.py
ts() { date -u +"%H:%M:%S"; }
vmx() { timeout 170 colab exec -s $S --timeout 150 "$@" -f $JOB </dev/null 2>&1; }   # vmx --env STAGE=... --env ...
wait_tag() { # tag, max minutes
  local tag=$1 end=$(( $(date +%s) + $2*60 )) out
  while true; do
    out=$(vmx --env STAGE=poll | cut -c1-200)
    if echo "$out" | grep -q "== $tag: FINISHED exit=0"; then echo "[$(ts)] $tag finished ok"; return 0; fi
    if echo "$out" | grep -q "== $tag: FINISHED exit=[1-9]"; then echo "[$(ts)] $tag FAILED"; echo "$out" | grep -A6 "== $tag" | tail -8; return 1; fi
    if [ "$(date +%s)" -ge "$end" ]; then echo "[$(ts)] $tag DEADLINE"; return 2; fi
    sleep 110
  done
}
echo "[$(ts)] === model $M (e13l=$E13, next=$NEXT)"
wait_tag build 45 || exit 1
wait_tag dl_$M 40 || exit 1
OWNC=${OWNC:-$(git rev-parse HEAD)}
echo "[$(ts)] own checkout -> $OWNC"; vmx --env STAGE=own --env OWN_COMMIT=$OWNC | tail -2
for f in e13l_texts_qwen.json e13l_texts_gemma2.json; do colab upload $SP/e13/$f /content/texts/$f -s $S </dev/null 2>&1 | tail -1 | cut -c1-100; done
KG=""; [ "$E13" = yes ] && KG="--env KEEP_GGUF=1"
echo "[$(ts)] start C5-B proc $M"
vmx --env STAGE=proc --env MODEL=$M --env ROT=off $KG | tail -1
if [ "$NEXT" != none ]; then echo "[$(ts)] start dl $NEXT"; vmx --env STAGE=dl --env MODEL=$NEXT | tail -1; fi
wait_tag proc_$M 90 || exit 1
echo "[$(ts)] C5-B proc $M done"
vmx --env STAGE=poll | tail -4 | cut -c1-200
if [ "$E13" = yes ]; then
  echo "[$(ts)] start E13-L $M"
  NC=""; [ "$M" = qwen2.5-14b ] && NC="--env NCTX_CHECK=1"   # E13L-A3: the n_ctx check of A3 point 1 runs on the first model only
  vmx --env STAGE=e13l --env MODEL=$M $NC | tail -1
  E13RC=0
  if wait_tag e13l_$M 120; then
    echo "[$(ts)] E13-L $M done"
    vmx --env STAGE=pack --env MODEL=$M --env E13L=1 | tail -2 | tee $SP/c5b_pack_${M}_e13l.txt
  else
    # the E13-L stage failed (e.g. the NCTX CHECK of E13L-A3): pack whatever exists as evidence, still pack+download the
    # C5-B rotoff data of this model, then exit non-zero - the agent stops and reports; nothing is collected blindly
    echo "[$(ts)] E13-L $M FAILED - packing evidence and the C5-B data before exiting"
    vmx --env STAGE=pack --env MODEL=$M --env E13L=1 | tail -2 | tee $SP/c5b_pack_${M}_e13l.txt
    E13RC=1
  fi
fi
vmx --env STAGE=pack --env MODEL=$M --env ROT=off | tail -2 | tee $SP/c5b_pack_${M}_rotoff.txt
mkdir -p $SP/c5b_dl
for z in rotoff e13l; do
  [ "$z" = e13l ] && [ "$E13" != yes ] && continue
  f=$SP/c5b_pack_${M}_$z.txt; sh=$(grep -o 'sha256 [0-9a-f]*' $f | cut -d' ' -f2)
  colab download -s $S /content/out_${M}-$z.zip $SP/c5b_dl/out_${M}-$z.zip </dev/null 2>&1 | tail -1 | cut -c1-120
  loc=$(sha256sum $SP/c5b_dl/out_${M}-$z.zip | cut -d' ' -f1)
  [ "$sh" = "$loc" ] && echo "[$(ts)] $M-$z sha256 OK $loc" || echo "[$(ts)] $M-$z sha256 MISMATCH vm=$sh local=$loc"
done
echo "[$(ts)] === model $M finished"
[ "${E13RC:-0}" != 0 ] && { echo "[$(ts)] === model $M: E13-L FAILED, stopping the chain here"; exit 1; }
exit 0
