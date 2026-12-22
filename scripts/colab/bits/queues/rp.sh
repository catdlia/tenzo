. /content/queues/lib.sh
for m in granite-3.3-2b phi-4-mini salamandra-2b; do
  run $m-rotpre1 --model $m --stage ntrex --no-lstar --levels 8,16,32 --extra noq --eager-windows 0 --rot-pre 1 --langs $LG; clean
done
