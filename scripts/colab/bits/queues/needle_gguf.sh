# order long_4: archive of the build, then the GGUF files by the order's own function, on the CPU beside the GPU work
. /content/queues/lib.sh
at $L tenzo_long || exit 9
mkdir -p /content/needle_build; tar czf /content/needle_build/build.tar.gz --exclude='*.o' --exclude='*.a' -C /content/w build; ls -la /content/needle_build
for m in llama-3.1-8b qwen2.5-7b gemma-3-4b qwen3-4b llama-3.2-3b; do
  nice -n 10 python -c "import sys, pathlib; sys.path.insert(0, 'scripts'); import long_engine as e; e.gguf(pathlib.Path('/content/w'), '$m')"; echo "GGUF $m rc=$? $(date +%T)"
done
