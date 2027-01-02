#!/bin/bash
# Laptop-side loop: every PERIOD seconds list /content/bits of one session and run collect_bits_live.py for every
# <model>.legacy32[.rotN] directory there. Never deletes anything on the VM. Ends when the session is gone.
# With a queue name: once <queue>.done was on the VM before a pass and that pass missed nothing, the log is saved and
# the session is stopped (no idle units).
#   collect_loop.sh <session> [period] [last queue]
cd "$(dirname "$0")/../../.." || exit 3
S=$1; P=${2:-300}; Q=$3; fail=0; LOGS=/tmp/tenzo-colab-scratch/logs; mkdir -p $LOGS
while :; do
  end=""; bad=""
  [ -n "$Q" ] && timeout 90 colab ls -s "$S" /content/bits_markers </dev/null 2>&1 | grep -qxF "$Q.done" && end=1
  L=$(timeout 90 colab ls -s "$S" /content/bits </dev/null 2>&1); lrc=$?
  D=$(echo "$L" | grep -oE '[A-Za-z0-9._-]+\.legacy32[A-Za-z0-9.]*')
  if [ $lrc -ne 0 ]; then      # an empty directory is not a failure (orders with their own output directory)
    fail=$((fail+1)); echo "$(date +%T) no listing ($fail): $(echo "$L" | tail -1 | cut -c1-150)"
    if [ $fail -ge 6 ] && o=$(timeout 60 colab sessions </dev/null 2>&1) && ! echo "$o" | grep -q "\[$S\]"; then echo "session $S is gone"; exit 0; fi
  else
    fail=0
    for d in $D; do
      m=${d%%.legacy32*}; v=${d#"$m".legacy32}
      r=$(timeout 900 python3 scripts/colab/bits/collect_bits_live.py --session "$S" --model "$m" --variant "$v" </dev/null 2>&1 | tr '\n' ' ')
      echo "$(date +%T) $r"
      echo "$r" | grep -q "mirrored to" || bad=1
    done
  fi
  if ! t=$(timeout 900 python3 scripts/colab/bits/collect_tree.py --session "$S" --map /content/long=~/tenzo-refs/long-raw/colab/long \
      --map /content/gguf_kl=~/tenzo-refs/bits-raw/_colab_gguf_pilot1 --map /content/gguf_kl2=~/tenzo-refs/bits-raw/_colab_gguf --map /content/gguf_f32=~/tenzo-refs/bits-raw/_colab_gguf_f32 --map /content/da11/bits=~/tenzo-refs/bits-raw/_colab_da11/bits --map /content/da13=~/tenzo-refs/bits-raw/_colab_da13 --map /content/da14=~/tenzo-refs/bits-raw/_colab_da14 --map /content/da12=~/tenzo-refs/bits-raw/_colab_da12 --map /content/da17=~/tenzo-refs/bits-raw/_colab_da17 --map /content/da17c=~/tenzo-refs/bits-raw/_colab_da17c_00ad1fe7_9b --map /content/da22=~/tenzo-refs/bits-raw/_colab_da22_ac83fb95 --map /content/da17p=~/tenzo-refs/bits-raw/_colab_da17p --map /content/da17g7=~/tenzo-refs/bits-raw/_colab_da17g7 --map /content/da16out=~/tenzo-refs/bits-raw/_colab_da16 --map /content/da16bout=~/tenzo-refs/bits-raw/_colab_da16b --map /content/da18out=~/tenzo-refs/bits-raw/_colab_da18 --map /content/da19out=~/tenzo-refs/bits-raw/_colab_da19 --map /content/wq_siblings=~/tenzo-refs/bits-raw/_colab_wq_siblings/bits --map /content/cure=~/tenzo-refs/long-raw/colab/cure --map /content/noise=~/tenzo-refs/critic-raw/noise --map /content/noise_check=~/tenzo-refs/critic-raw/noise_check --map /content/fix=~/tenzo-refs/fix-raw/colab --map /content/needle=~/tenzo-refs/long-raw/colab/needle --map /content/wq=~/tenzo-refs/bits-raw/_colab_wq/bits </dev/null 2>&1); then bad=1; fi
  echo "$(date +%T) $(echo "$t" | tail -1 | cut -c1-250)"
  # exec heartbeat: two sessions without kernel activity were killed by the server after 35 min to 2 h
  echo "$(date +%T) beat: $(timeout 60 colab exec -s "$S" --timeout 45 -f scripts/colab/bits/vm_beat.py </dev/null 2>&1 | tr '\n' ' ' | cut -c1-200)"
  timeout 90 colab download -s "$S" /content/bits_run.log $LOGS/$S.log </dev/null >/dev/null 2>&1
  if [ -n "$end" ] && [ -z "$bad" ]; then
    echo "$(date +%T) queue $Q ended, everything collected: stopping $S"
    timeout 90 colab stop -s "$S" </dev/null 2>&1 | tail -1
    timeout 60 colab sessions </dev/null 2>&1 | grep -qF "[$S]" || { systemctl --user stop "colab-wd*-$S.timer" 2>/dev/null; exit 0; }
  fi
  sleep "$P"
done
