[ -d /content/tenzo_rp/.git ] || git clone -q --filter=blob:none https://github.com/catdlia/tenzo.git /content/tenzo_rp; git -C /content/tenzo_rp checkout -q 398717a9d1b413dd4f579c3463d8446bd053f818 || exit 1
TENZO=/content/tenzo_rp
. /content/queues/lib.sh
for m in granite-3.3-2b phi-4-mini salamandra-2b; do
  run $m-rotpre1 --model $m --stage ntrex --no-lstar --levels 8,16,32 --extra noq --eager-windows 0 --rot-pre 1 --langs $LG; clean
done
