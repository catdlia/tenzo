# L4 / A100: D2 pairs Mistral -> Bielik, LeoLM (NTREX) with WMT24++ of core_1 item 3; PLLuM WMT24++ (item 2); Krikri; then the 9B trio
. /content/queues/lib.sh
nvidia-smi --query-gpu=name --format=csv,noheader | grep -qE 'L4|T4' || compat
N="--stage ntrex $G --extra noq,q4_0 --langs $LG"
V="--stage wmt24pp $G --extra noq --langs $LG"
for m in mistral-7b bielik-7b; do run $m-ntrex --model $m $N; run $m-wmt --model $m $V; clean; done
run leolm-7b-ntrex --model leolm-7b $N; clean
ROWS=5 run pllum-8b-wmt --model pllum-8b $V; clean
run krikri-8b-ntrex --model krikri-8b $N; clean
ROWS=5 run llama-3.1-8b-wmt --model llama-3.1-8b $V; clean
for m in gemma-2-9b-it mamaylm-9b bggpt-9b granite-3.3-8b qwen3-8b eurollm-9b-it; do run $m-ntrex --model $m $N; clean; done
