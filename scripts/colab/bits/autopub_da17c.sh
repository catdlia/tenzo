#!/bin/bash
# D-A17 (cloud_req_core_34): commits a pair once the collector has brought its pair.done and every file of its manifest.sha256 matches.
# To git go the outputs (model translations with sentence hashes; no FLORES texts), meta, power, gates, logs, the manifest and the state.
# Log /tmp/tenzo-colab-scratch/autopub_da17c.log: PUBLISHED, PUBFAIL, END.   autopub_da17c.sh <session>
cd "$(dirname "$0")/../../.." || exit 3
S=$1; A=$HOME/tenzo-refs/bits-raw/_colab_da17c_00ad1fe7_9b; R=results/2026-12-22_req/core_da17/colab_00ad1fe7_9b
L=/tmp/tenzo-colab-scratch/autopub_da17c.log; mkdir -p "$(dirname $L)"
pass() {
  local p f new
  exec 9>/tmp/tenzo-colab-scratch/git.lock; flock 9
  if [ -e "$A/mem9b/mem9b.json" ] && ! cmp -s "$A/mem9b/mem9b.json" "$R/mem9b/mem9b.json"; then      # core 35, item 2
    mkdir -p "$R/mem9b/logs" && cp "$A/mem9b/mem9b.json" "$R/mem9b/" && cp "$A"/mem9b/logs/*.log "$R/mem9b/logs/"
    if git add "$R/mem9b" && git commit -qm "data(bits-colab): order D-A17, memory probe of 9B on the L4, ac96cf3e" -- "$R/mem9b" && git push -q origin HEAD
    then echo "$(date +%T) PUBLISHED $(git log -1 --format=%h) mem9b" >> $L; else echo "$(date +%T) PUBFAIL mem9b" >> $L; fi
  fi
  for p in 9b 7b; do
    [ -e "$A/$p/pair.done" ] && [ -e "$A/$p/manifest.sha256" ] || continue
    ( cd "$A/$p" && sha256sum -c --quiet manifest.sha256 >/dev/null 2>&1 ) || continue      # not all mirrored yet
    new=()
    while read -r f; do
      src="$A/$p/$f"
      case $f in *outputs.jsonl)      # no raw FLORES texts in git: rows where the model repeated a sentence are cut
        python3 -I -B scripts/colab/bits/redact_flores.py "$src" /tmp/tenzo-colab-scratch/redact_outputs.jsonl > /tmp/tenzo-colab-scratch/redact.log 2>&1 \
          || { echo "$(date +%T) PUBFAIL $p/$f: redaction failed" >> $L; continue; }
        grep -qx '0 rows removed' /tmp/tenzo-colab-scratch/redact.log || echo "$(date +%T) REDACTED $p/$f: $(cat /tmp/tenzo-colab-scratch/redact.log)" >> $L
        src=/tmp/tenzo-colab-scratch/redact_outputs.jsonl;; esac
      cmp -s "$src" "$R/$p/$f" && continue
      [ "$(stat -c %s "$src")" -lt 5000000 ] || { echo "$(date +%T) PUBFAIL $p/$f: over 5 MB" >> $L; continue; }
      mkdir -p "$(dirname "$R/$p/$f")" && cp "$src" "$R/$p/$f" && new+=("$R/$p/$f")
    done < <(sed 's/^[0-9a-f]*  //' "$A/$p/manifest.sha256"; echo manifest.sha256; echo pair.done)
    [ ${#new[@]} -gt 0 ] || continue
    for f in selftest.log state.json; do [ -e "$A/$f" ] && cp "$A/$f" "$R/$f" && new+=("$R/$f"); done
    if git add "${new[@]}" && git commit -qm "data(bits-colab): order D-A17, pair $p $(cat "$A/$p/pair.done"), Colab, 00ad1fe7" -- "${new[@]}" && git push -q origin HEAD
    then echo "$(date +%T) PUBLISHED $(git log -1 --format=%h) ${#new[@]} files, pair $p $(cat "$A/$p/pair.done")" >> $L
    else echo "$(date +%T) PUBFAIL commit or push of pair $p" >> $L; fi
  done
  git status -sb | head -1 | grep -q ahead && git push -q origin HEAD
  flock -u 9; }
while :; do
  last=""; systemctl --user is-active -q colab-collect-$S.service || systemctl --user is-active -q colab-after-$S.service || last=1
  pass
  [ -n "$last" ] && { echo "$(date +%T) END" >> $L; exit 0; }
  sleep 600
done
