# sourced by the queue files of the second generation (setup2.py checked the commit out already)
cd ${TENZO:-/content/tenzo}
trap 'echo "rc=$? end" > /content/bits_markers/$(basename "$0" .sh).done' EXIT   # whatever happens, the collector sees the end
export PYTHONPATH=python HF_HOME=/content/hf OUT=/content/bits PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
G="--no-lstar --levels 8,11,16,23,32,64"
LG=eng,ukr,deu,pol,ces,bul,tur,ell
# run TAG args...: first with ROWS (default 9), after a failure once more with --rows 5 (finished pairs are skipped)
run() {
  local tag=$1; shift
  python scripts/bits_measure.py --out $OUT --rows ${ROWS:-9} "$@"; local rc=$?
  if [ $rc -ne 0 ]; then echo "RETRY rows 5: $tag rc=$rc"; python scripts/bits_measure.py --out $OUT --rows 5 "$@"; rc=$?; fi
  echo "rc=$rc $tag" > /content/bits_markers/$tag.done
}
clean() { rm -rf $HF_HOME/hub/models--*; }
compat() { # gate of a new card type: 0.03 bit
  python scripts/bits_measure.py --model llama-3.2-3b --langs eng,ukr --stage ntrex --no-lstar --levels 8,16,32 --extra noq --out /content/compat
  COMPAT_DIR=/content/compat python /content/queues/compat_check.py; local rc=$?
  echo "rc=$rc compat" > /content/bits_markers/compat.done; clean
  [ $rc -eq 0 ] || { echo "COMPAT FAILED: nothing is measured on this card"; exit 1; }
}
