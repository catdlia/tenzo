#!/bin/bash
# D-A18 / D-A19: commits what the collector brought, one model (or model and rotation) at a time once it has its `done` marker:
# windows.csv and meta.json only, to core_da18/ and core_da19/. Log /tmp/tenzo-colab-scratch/autopub_da18.log: PUBLISHED, PUBFAIL,
# END.   autopub_da18.sh <session>
cd "$(dirname "$0")/../../.." || exit 3
S=$1; L=/tmp/tenzo-colab-scratch/autopub_da18.log; mkdir -p "$(dirname $L)"; fail=0
pass() {
  local n A R f d new steps
  exec 9>/tmp/tenzo-colab-scratch/git.lock; flock 9
  for n in 18 19; do
    A=$HOME/tenzo-refs/bits-raw/_colab_da$n; R=results/2026-12-22_req/core_da$n; new=()
    while read -r f; do
      cmp -s "$A/$f" "$R/$f" && continue
      [ "$(stat -c %s "$A/$f")" -lt 5000000 ] || { echo "$(date +%T) PUBFAIL $f: over 5 MB" >> $L; continue; }
      mkdir -p "$(dirname "$R/$f")" && cp "$A/$f" "$R/$f" && new+=("$R/$f")
    done < <( cd "$A" 2>/dev/null && find . -name done -printf '%h\n' | sed 's#^\./##' | while read -r d; do ls "$d/windows.csv" "$d/meta.json" 2>/dev/null; done
              cd "$A" 2>/dev/null && ls setup.done >/dev/null 2>&1 && ls versions.txt versions_7b.txt selftest.log 2>/dev/null )
    [ ${#new[@]} -gt 0 ] || continue
    steps=$(printf '%s\n' "${new[@]}" | sed "s#^$R/##; s#/[^/]*\$##" | sort -u | grep -v '\.' | tr '\n' ' ')
    if git add "${new[@]}" && git commit -qm "data(bits-colab): order D-A$n, ${steps:-setup} rows 5, Colab, f1e8c442" -- "${new[@]}" && git push -q origin HEAD
    then echo "$(date +%T) PUBLISHED $(git log -1 --format=%h) ${#new[@]} files D-A$n ${steps}" >> $L; fail=0
    else fail=$((fail+1)); [ $fail = 3 ] && echo "$(date +%T) PUBFAIL commit or push" >> $L; fi
  done
  git status -sb | head -1 | grep -q ahead && git push -q origin HEAD
  flock -u 9; }
while :; do
  last=""; systemctl --user is-active -q colab-collect-$S.service || systemctl --user is-active -q colab-after-$S.service || last=1
  pass
  [ -n "$last" ] && { echo "$(date +%T) END" >> $L; exit 0; }
  sleep 600
done
