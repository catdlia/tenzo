# the Mistral pairs, NTREX and WMT24++ (core_1 item 3), only if core gives them back
. /content/queues/lib.sh
for m in mistral-7b bielik-7b leolm-7b; do
  run $m-ntrex --model $m --stage ntrex $G --extra noq,q4_0 --langs $LG
  [ $m = leolm-7b ] || run $m-wmt --model $m --stage wmt24pp $G --extra noq --langs $LG
  clean
done
