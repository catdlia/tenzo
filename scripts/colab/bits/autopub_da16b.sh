#!/bin/bash
# D-A16b: commits what the collector brought, one step at a time: a train/ or measure/ directory once it has its `done` marker, and the
# top files once their step is marked. To git go windows.csv, meta.json, train_meta.json, loss curves, hashes: never weights or texts
# (they stay on the VM). Log /tmp/tenzo-colab-scratch/autopub_da16b.log: PUBLISHED, PUBFAIL, END.   autopub_da16b.sh <session>
cd "$(dirname "$0")/../../.." || exit 3
S=$1; A=$HOME/tenzo-refs/bits-raw/_colab_da16b; R=results/2026-12-22_req/core_da16b
H=$(sed -n 's/^A16B=\(.\{8\}\).*/\1/p' scripts/colab/bits/queues/lib.sh)      # the commit of the code this run uses
L=/tmp/tenzo-colab-scratch/autopub_da16b.log; mkdir -p "$(dirname $L)"; fail=0
list() { ( cd "$A" 2>/dev/null || exit
  [ -e setup.done ] && ls versions.txt selftest.log 2>/dev/null
  [ -e prepare.done ] && ls prepare.json dedup_log.json dedup_log.json.gz 2>/dev/null
  [ -e probe.done ] && ls probe_verdict.json probe.log 2>/dev/null
  [ -e cost.done ] && ls cost_plan.json cost.log 2>/dev/null
  for d in train/* measure/*/*; do [ -e "$d/done" ] && find "$d" -type f ! -name done ! -name '*.dl'; done ); }
pass() {
  local f new=() steps
  exec 9>/tmp/tenzo-colab-scratch/git.lock; flock 9
  while read -r f; do
    cmp -s "$A/$f" "$R/$f" && continue
    [ "$(stat -c %s "$A/$f")" -lt 5000000 ] || { echo "$(date +%T) PUBFAIL $f: over 5 MB" >> $L; continue; }
    mkdir -p "$(dirname "$R/$f")" && cp "$A/$f" "$R/$f" && new+=("$R/$f")
  done < <(list)
  if [ ${#new[@]} -gt 0 ]; then
    steps=$(printf '%s\n' "${new[@]}" | sed "s#^$R/##; s#/[^/]*\$##" | sort -u | grep / | tr '\n' ' ')
    if git add "${new[@]}" && git commit -qm "data(bits-colab): order D-A16b, ${steps:-setup, data summary or cost plan}, Colab A100, $H" -- "${new[@]}" && git push -q origin HEAD
    then echo "$(date +%T) PUBLISHED $(git log -1 --format=%h) ${#new[@]} files ${steps}" >> $L; fail=0
    else fail=$((fail+1)); [ $fail = 3 ] && echo "$(date +%T) PUBFAIL commit or push" >> $L; fi
  fi
  git status -sb | head -1 | grep -q ahead && git push -q origin HEAD
  flock -u 9; }
while :; do
  last=""; systemctl --user is-active -q colab-collect-$S.service || systemctl --user is-active -q colab-after-$S.service || last=1
  pass
  [ -n "$last" ] && { echo "$(date +%T) END" >> $L; exit 0; }
  sleep 600
done
