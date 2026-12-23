# everything that needs only the CPU, one after another, while the card works; plan lines wait for this script by its name
bash /content/queues/gguf_build.sh
bash /content/queues/needle_gguf.sh
bash /content/queues/cure_build.sh; touch /content/cure.built
