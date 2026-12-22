# order core_3 (amendment D-A6): weights quantized, cache untouched; b551507
. /content/queues/lib.sh
OUT=/content/wq
P="--stage wq --no-lstar --eager-windows 0 --levels 8,11,16,23,32,64"
python scripts/bits_measure.py --out /content/smoke_wq --model granite-3.3-2b $P --langs eng --max-windows 1; rc=$?
echo "rc=$rc wq pilot" > /content/bits_markers/wqpilot.done; [ $rc -eq 0 ] || exit 1
for m in granite-3.3-2b phi-4-mini gemma-2-2b-it falcon3-3b salamandra-2b; do run $m-wq --model $m $P --langs $LG; rm -rf $HF_HOME/hub/models--*${m%%-*}*; done
run tinyllama-1.1b-wq --model tinyllama-1.1b --regime fp32 $P --langs $LG; rm -rf $HF_HOME/hub/models--TinyLlama*
