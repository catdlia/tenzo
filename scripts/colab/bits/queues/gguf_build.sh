# orders core_5/6: the llama.cpp build on the CPU while the card works; ggufpilot waits for this script by its name
. /content/queues/lib.sh
at $GK tenzo_gguf || exit 9
# archive of the finished T4 build (3 h on 2 cores); objects of the CPU backend are native code, so they are always compiled again
A=/content/queues/build_kl_t4.tar.gz
if nvidia-smi --query-gpu=name --format=csv,noheader | grep -q T4 && [ -s $A ] && [ ! -e /content/wg/b_kl ]; then
  mkdir -p /content/wg && tar xzf $A -C /content/wg && find /content/wg/b_kl /content/wg/b_q -path '*ggml-cpu*' -name '*.o' -delete
fi
PYTHONPATH=$PWD/scripts:$PWD/python nice -n 5 python scripts/gguf_kl.py build --work /content/wg --cuda; echo "GGUFBUILD rc=$? $(date +%T)"; touch /content/gguf.built
