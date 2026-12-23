# everything that needs only the CPU, one after another, while the card works; plan lines wait for this script by its name
if ! nvidia-smi --query-gpu=name --format=csv,noheader | grep -q T4; then bash /content/queues/gguf_build.sh; touch /content/gguf.built; fi
bash /content/queues/needle_gguf.sh
bash /content/queues/cure_build.sh; touch /content/cure.built
