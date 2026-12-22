# L4 / A100, order of cloud_1_night.txt: Krikri (NTREX), PLLuM and Llama-3.1-8B on WMT24++ (core_1 item 2), the Gemma-2-9B trio, the rest.
# Mistral, Bielik and LeoLM go to Kaggle (core); they come here only if core gives them back (queue d2m).
. /content/queues/lib.sh
nvidia-smi --query-gpu=name --format=csv,noheader | grep -qE 'L4|T4' || compat
N="--stage ntrex $G --extra noq,q4_0 --langs $LG"
V="--stage wmt24pp $G --extra noq --langs $LG"
run krikri-8b-ntrex --model krikri-8b $N; clean
for m in llama-3.1-8b pllum-8b; do ROWS=5 run $m-wmt --model $m $V; clean; done
for m in gemma-2-9b-it mamaylm-9b bggpt-9b granite-3.3-8b qwen3-8b eurollm-9b-it; do run $m-ntrex --model $m $N; clean; done
