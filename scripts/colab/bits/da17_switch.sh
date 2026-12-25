#!/bin/bash
# core 25 Dec 19:39: D-A17 goes to A100 (35 units) if L4 is not given within an hour after D-A12 ends. From then both the L4 queue
# (n9) and an A100 queue (n10) wait; the first that gets a card stops the other, and D-A17 stays on that card to the end.
#   da17_switch.sh <commit of D-A17>
cd "$(dirname "$0")/../../.." || exit 3
C=$1; B=scripts/colab/bits
act() { systemctl --user is-active -q "$1"; }
won() { pgrep -f "bits/boot.sh $1 " >/dev/null || act colab-collect-$1.service; }      # it has a card: booting or running
say() { echo "$(date +%T) $*"; }
while act colab-after-n8.service || act colab-collect-n8.service; do sleep 120; done
say "D-A12 session n8 is gone; L4 has one hour"
for i in $(seq 60); do won n9 && { say "L4 given, no switch"; exit 0; }; sleep 60; done
act colab-after-n9.service || { say "n9 queue is not running: nothing to switch"; exit 1; }
say "no L4 within the hour: queueing A100 as n10 (35 units)"
systemd-run --user --unit=colab-after-n10 --setenv=PATH="$PATH" --setenv=SLEEP=300 --setenv=LEAN=1 --setenv=UNITS=35 \
  "$PWD/$B/alloc.sh" n10 A100:plan_da17.txt 30300 "$C" plan_da17.txt || exit 4
systemd-run --user --unit=colab-autopub-n10 --setenv=PATH="$PATH" "$PWD/$B/autopub_da17.sh" n10 || say "publisher n10 not started"
while :; do
  if won n9; then systemctl --user stop colab-after-n10.service; timeout 90 colab stop -s n10 </dev/null 2>&1 | tail -1; say "L4 came first: A100 queue stopped"; exit 0; fi
  if won n10; then systemctl --user stop colab-after-n9.service; timeout 90 colab stop -s n9 </dev/null 2>&1 | tail -1; say "A100 came: L4 queue stopped"; exit 0; fi
  act colab-after-n10.service || { say "n10 queue ended without a card"; exit 1; }
  sleep 30
done
