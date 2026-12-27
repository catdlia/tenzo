#!/bin/bash
# Quiet waiter over several sessions: the first look after MIN seconds, then every 5 min. Ends on a new matching line in their
# collected logs, allocation journals or the publishers' logs, a new letter, a session whose allocation and collector are both
# gone, or MAX seconds. Local files only.   wait_two.sh <MIN> <MAX> <session>...
MIN=$1; MAX=$2; shift 2; SS="$*"
QD=/home/illia/CLionProjects/untitled/.agents/run/queue; T=/tmp/tenzo-colab-scratch; B=$T/wait2.base
PAT=${PAT:-'DA12 FAIL|DA12 .*(crashed|skipped)|DA12FORECAST|DA12 BUILD ok|DA12 SMOKE|DA17 (FAIL|SKIP|SELFTEST)|DA17STEP1|DA17FORECAST|DA1[89] (FAIL|SETUP|MEASURED)|DA18GATE|DA18FORECAST|DA17 [^ ]+ (GO|STOP|done)|DA17TIME|DA17POWER|DA17MEM|DA17GATE.*FAIL|DA16 (FAIL|SETUP|PREPARE|TRAINED|data|COST)|DA16PROBE|DA16FORECAST|FAILED|price unknown|PLAN END .* rc=[1-9]|Traceback|Error: |out of memory'}
q() { ls $QD | grep -E '^(cloud|colab)_' | sort; }
e() { local S f
  for S in $SS; do
    [ -f $T/logs/$S.log ] && tr '\r' '\n' < $T/logs/$S.log | grep -aE "$PAT" | sed "s/^/$S: /"
    journalctl --user -u colab-after-$S --no-pager -o cat | grep -E 'SETUP FAILED|NO VM WATCHDOG|QUEUE NOT STARTED|MISSING |queue not up|balance .* below|exists already|BOOT OK|^[A-Z0-9]*RATE ' | sed "s/^/$S: /"
  done
  for f in $T/autopub.log $T/autopub_da17.log $T/autopub_da16.log $T/autopub_da16b.log $T/autopub_da18.log; do [ -f $f ] && grep -aE 'PUBFAIL|GATEFAIL|MILESTONE|[0-9] END$' $f | sed "s/^/pub: /"; done; }
dead() { local S; for S in $SS; do systemctl --user is-active -q colab-after-$S.service || systemctl --user is-active -q colab-collect-$S.service || echo $S; done; }
[ -f $B.q ] || { q > $B.q; : > $B.e; }
d0=$(dead); t0=$SECONDS
while :; do
  sleep $(( SECONDS - t0 < MIN ? MIN - (SECONDS - t0) : 300 ))
  e > $B.now
  if [ -n "$(q | grep -vxFf $B.q)" ] || grep -qvxFf $B.e $B.now || [ "$(dead)" != "$d0" ] || [ $((SECONDS - t0)) -ge $MAX ]; then break; fi
done
date
for S in $SS; do
  echo "$S allocation: $(systemctl --user is-active colab-after-$S.service)  collector: $(systemctl --user is-active colab-collect-$S.service)  $(journalctl --user -u colab-after-$S --no-pager -o cat | grep -E ': |BOOT OK' | tail -1 | cut -c1-90)"
done
echo "new log lines:"; grep -vxFf $B.e $B.now | cut -c1-400; cp $B.now $B.e
echo "new letters:"; q | grep -vxFf $B.q; q > $B.q
