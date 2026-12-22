# long_4..6: the llama.cpp build (archive of the T4 build when the card is a T4, else a new build), then the GGUF files by the
# order's own function; all on the CPU beside the GPU work. needle()/needlemain() wait for this script by its name.
. /content/queues/lib.sh
at $LM tenzo_longm || exit 9
A=/content/queues/build_t4.tar.gz
if nvidia-smi --query-gpu=name --format=csv,noheader | grep -q T4 && [ -s $A ]; then mkdir -p /content/w && tar xzf $A -C /content/w; fi
nice -n 10 python scripts/long_engine.py --work /content/w --out /content/needle --stage build; echo "NEEDLE BUILD rc=$? $(date +%T)"
if nvidia-smi --query-gpu=name --format=csv,noheader | grep -q L4; then mkdir -p /content/needle_build; tar czf /content/needle_build/build_l4.tar.gz --exclude='*.o' --exclude='*.a' -C /content/w build; fi
/content/w/build/llamacpp_needle --help >/dev/null 2>&1; echo "needle binary starts: rc=$? (127 or 126 = it does not)"
for m in llama-3.1-8b qwen2.5-7b gemma-3-4b; do
  nice -n 10 python -c "import sys, pathlib; sys.path.insert(0, 'scripts'); import long_engine as e; e.gguf(pathlib.Path('/content/w'), '$m')"; echo "GGUF $m rc=$? $(date +%T)"
done
