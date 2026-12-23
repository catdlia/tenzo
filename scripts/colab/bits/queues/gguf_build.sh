# orders core_5/6: the llama.cpp build on the CPU while the card works; ggufpilot waits for this script by its name
. /content/queues/lib.sh
at $GK tenzo_gguf || exit 9
PYTHONPATH=$PWD/scripts:$PWD/python nice -n 5 python scripts/gguf_kl.py build --work /content/wg --cuda; echo "GGUFBUILD rc=$? $(date +%T)"; touch /content/gguf.built
