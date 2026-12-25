#!/bin/bash
# After a session is READY: both watchdogs, setup, queue upload, detached driver, laptop collector.
#   boot.sh <session> <watchdog seconds> <commit> <plan file in queues/, e.g. plan_l4.txt>
# A running plan is changed with:  colab upload -s <session> <file> /content/queues/plan.txt
cd "$(dirname "$0")/../../.." || exit 3
W=scripts/colab/bits; S=$1; T=$2; C=$3; Q=$4
mkdir -p /tmp/tenzo-colab-scratch/logs      # /tmp is empty after a reboot of the laptop
# UNITS=N: the limit of the order in compute units. The price of this card is read now and gives the seconds: watchdogs and /content/queues/lim
if [ -n "$UNITS" ]; then
  for i in 1 2 3 4 5 6 7 8; do R=$(timeout 60 colab usage </dev/null 2>&1 | grep -oE 'Usage rate: [0-9.]+' | grep -oE '[0-9.]+$'); awk "BEGIN{exit !(${R:-0} > 0.5)}" && break; sleep 15; done
  awk "BEGIN{exit !(${R:-0} > 0.5)}" || { R=12; echo "price unknown, taking $R units per hour"; }
  T=$(awk "BEGIN{printf \"%d\", $UNITS / $R * 3600}"); echo $T > /tmp/tenzo-colab-scratch/lim
  echo "DA12RATE $S: $R units per hour, limit $UNITS units = $T s"
fi
systemctl --user stop colab-wd-$S.timer 2>/dev/null; systemctl --user reset-failed colab-wd-$S.service 2>/dev/null
systemd-run --user --unit=colab-wd-$S --setenv=PATH="$PATH" --on-active=$T "$(command -v colab)" stop -s "$S" || exit 4
x() { timeout $1 colab exec -s "$S" --timeout "$@" </dev/null 2>&1 | tail -15; }
x 90 --env WATCHDOG_S=$T -f $W/vm_watchdog.py | tee /tmp/tenzo-colab-scratch/boot_$S.log | grep -q "WATCHDOG OK" || { echo "NO VM WATCHDOG, stopping $S"; timeout 90 colab stop -s "$S" </dev/null; exit 6; }
x 900 --env COMMIT=$C -f $W/setup2.py | tee /tmp/tenzo-colab-scratch/boot_$S.log | grep -q "SETUP OK" || { echo "SETUP FAILED, stopping $S"; timeout 90 colab stop -s "$S" </dev/null; exit 5; }
cp $W/queues/$Q /tmp/tenzo-colab-scratch/plan.txt || exit 7
for f in $W/queues/lib.sh $W/queues/plan_runner.sh $W/compat_check.py /tmp/tenzo-colab-scratch/plan.txt; do timeout 90 colab upload -s "$S" "$f" /content/queues/$(basename "$f") </dev/null 2>&1 | tail -1 & done; wait
for f in da11_gates.py da13_gates.py da14_card.py da12_gates.py da12_prep.py; do timeout 90 colab upload -s "$S" $W/queues/$f /content/queues/$f </dev/null 2>&1 | tail -1; done
if [ -z "$LEAN" ]; then      # LEAN=1: an order that needs neither llama.cpp build (D-A11)
cp ~/tenzo-refs/long-raw/colab/llamacpp_build_t4_7b923e6.tar.gz /tmp/tenzo-colab-scratch/build_t4.tar.gz
cp ~/tenzo-refs/bits-raw/_builds/ggufkl_build_t4_b218050.tar.gz /tmp/tenzo-colab-scratch/build_kl_t4.tar.gz
for f in $W/queues/{cpu_builds,prep,gguf_build,needle_gguf,cure_build}.sh /tmp/tenzo-colab-scratch/build_t4.tar.gz /tmp/tenzo-colab-scratch/build_kl_t4.tar.gz; do timeout 400 colab upload -s "$S" "$f" /content/queues/$(basename "$f") </dev/null 2>&1 | tail -1 & done; wait
fi
# finished pairs of a model that a dead session left half done go back, so that they are skipped (RESUME="model.legacy32 ...")
for m in $RESUME; do echo "import os; os.makedirs('/content/bits/$m', exist_ok=True)" > /tmp/tenzo-colab-scratch/mk.py; x 60 -f /tmp/tenzo-colab-scratch/mk.py
  for f in ~/tenzo-refs/bits-raw/_colab/bits/$m/*; do timeout 180 colab upload -s "$S" "$f" /content/bits/$m/$(basename "$f") </dev/null 2>&1 | tail -1; done; done
# RESTORE="local_dir:/content/dir": finished pairs of a run that a dead session left half done go back (checked by sha256), so they are skipped.
# Three rounds; if they fail, the da14 line leaves the plan (no run on a partial restore) and the card goes to the other lines.
if [ -n "$RESTORE" ]; then
  l=${RESTORE%%:*}; r=${RESTORE#*:}; T_=/tmp/tenzo-colab-scratch; todo=$(cd "$l" && ls); : > $T_/restore_$S.log
  printf 'import os; os.makedirs("%s", exist_ok=True)\n' "$r" > $T_/mk.py
  python3 -I - "$l" "$r" > $T_/chk.py <<'P'
import hashlib, pathlib, sys
want = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in pathlib.Path(sys.argv[1]).iterdir() if p.is_file()}
print(f"import hashlib, pathlib\nwant = {want!r}\nd = pathlib.Path({sys.argv[2]!r})")
print('bad = [n for n, h in want.items() if not (d / n).exists() or hashlib.sha256((d / n).read_bytes()).hexdigest() != h]')
print('print("RESTORE BAD" if bad else "RESTORE OK", len(want), bad)')
P
  for try in 1 2 3; do
    x 60 -f $T_/mk.py
    n=0; for f in $todo; do timeout 300 colab upload -s "$S" "$l/$f" "$r/$f" </dev/null 2>&1 | tail -1 & n=$((n+1)); [ $((n % 6)) = 0 ] && wait; done; wait
    x 90 -f $T_/chk.py > $T_/restore_$S.log
    grep -a RESTORE $T_/restore_$S.log
    grep -q "RESTORE OK" $T_/restore_$S.log && break
    bad=$(grep -a 'RESTORE BAD' $T_/restore_$S.log | grep -oE '[A-Za-z0-9_]+\.(csv|npz|json)'); [ -n "$bad" ] && todo=$bad
  done
  if ! grep -q "RESTORE OK" $T_/restore_$S.log; then
    echo "RESTORE FAILED, da14 skipped"
    grep -vE '(^| )da14$' $T_/plan.txt > $T_/plan.no_da14; mv $T_/plan.no_da14 $T_/plan.txt
    timeout 90 colab upload -s "$S" $T_/plan.txt /content/queues/plan.txt </dev/null 2>&1 | tail -1
  fi
fi
[ -z "$UNITS" ] || timeout 90 colab upload -s "$S" /tmp/tenzo-colab-scratch/lim /content/queues/lim </dev/null 2>&1 | tail -1
[ -n "$LEAN" ] || x 90 --env QUEUE=cpu_builds -f $W/bits_driver.py
x 90 --env QUEUE=plan_runner -f $W/bits_driver.py
systemctl --user reset-failed colab-collect-$S.service 2>/dev/null
systemd-run --user --unit=colab-collect-$S --setenv=PATH="$PATH" --property=MemoryMax=1G "$PWD/$W/collect_loop.sh" "$S" 240 plan_runner
echo "BOOT OK $S $Q $(date +%T)"
