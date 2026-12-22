# order long_4: the CUDA build of llama.cpp needs only the CPU, so it runs beside the GPU work
. /content/queues/lib.sh
at $L tenzo_long || exit 9
nice -n 10 python scripts/long_engine.py --work /content/w --out /content/needle --stage build
r=$?; echo "rc=$r needle build" > /content/bits_markers/needle_build.done; echo "NEEDLE BUILD rc=$r $(date +%T)"
