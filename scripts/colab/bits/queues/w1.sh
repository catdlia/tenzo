# order core_1, item 1: WMT24++ for the three Gemma-3 models (T4). First a pilot: 2 Greek windows (the T4 ran out of memory there before)
. /content/queues/lib.sh
python scripts/bits_measure.py --out /content/smoke --rows 9 --model gemma-3-4b-it --stage wmt24pp $G --extra noq --langs ell --max-windows 2
echo "rc=$? pilot" > /content/bits_markers/pilot.done
for m in gemma-3-4b-it mamaylm-4b bggpt-4b; do run $m-wmt --model $m --stage wmt24pp $G --extra noq --langs $LG; clean; done
