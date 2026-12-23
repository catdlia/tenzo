#!/bin/bash
# tenzo-l4, night of 24 Dec, no agent needed: waits for ~/card_free (from long) or 09:30 Warsaw time, decides the card check by itself (0.03 bit in each of pol, deu, ukr), goes on in the order of core, ends by 15:30.
B=$HOME/big; V=$B/tenzo/results/2026-12-23_big/vm; mkdir -p $B/marks; LIM=$(date -ud '2026-12-24 07:30' +%s)
echo "$(date +%F_%T) NIGHT waits for the card"
until [ -f ~/card_free ] || [ $(date +%s) -ge $LIM ]; do sleep 60; done
echo "$(date +%F_%T) card_free: $(ls ~/card_free 2>/dev/null || echo 'no, 09:30 came')"
bash $V/seven.sh card
python3 $B/tenzo/scripts/big_card.py $B/ref/mistral-7b.legacy32 $B/out/mistral-7b.legacy32 pol,deu,ukr | tee $B/logs/card_check.txt
if grep -q 'CARD PASS' $B/logs/card_check.txt; then touch $B/marks/card_ok; else touch $B/marks/card_fail; fi     # a check without a result counts as failed: the base is measured again
bash $V/seven.sh main
touch ~/card_free_after_big; echo "$(date +%F_%T) NIGHT END"
