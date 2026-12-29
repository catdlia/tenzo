#!/bin/bash
# After a session is READY: both watchdogs, setup, queue upload, detached driver, laptop collector.
#   boot.sh <session> <watchdog seconds> <commit> <plan file in queues/, e.g. plan_l4.txt>
# A running plan is changed with:  colab upload -s <session> <file> /content/queues/plan.txt
cd "$(dirname "$0")/../../.." || exit 3
W=scripts/colab/bits; S=$1; T=$2; C=$3; Q=$4
case $Q in plan_da17c_t4*) UNITS=${UNITS_T4:-60};; esac      # core 38: a T4 session never takes more than the pair's 60 units
mkdir -p /tmp/tenzo-colab-scratch/logs      # /tmp is empty after a reboot of the laptop
# The price of this card: `colab usage` gives the rate of the whole account, so the recorded rates of the other live sessions
# come off it. UNITS=N: the limit of the order in compute units; the price gives the seconds (watchdogs, /content/queues/lim)
others() { local L n f s=0; L=$(timeout 60 colab sessions </dev/null 2>&1)
  for f in /tmp/tenzo-colab-scratch/rate_*; do [ -f "$f" ] || continue; n=${f##*/rate_}
    [ "$n" != "$S" ] && echo "$L" | grep -qF "[$n]" && s=$(awk "BEGIN{print $s + $(cat "$f")}"); done; echo $s; }
rm -f /tmp/tenzo-colab-scratch/rate_$S; O=$(others)
for i in 1 2 3 4 5 6 7 8; do A=$(timeout 60 colab usage </dev/null 2>&1 | grep -oE 'Usage rate: [0-9.]+' | grep -oE '[0-9.]+$'); R=$(awk "BEGIN{print ${A:-0} - $O}"); awk "BEGIN{exit !($R > 0.5)}" && break; sleep 15; done
if awk "BEGIN{exit !($R > 0.5)}"; then echo $R > /tmp/tenzo-colab-scratch/rate_$S; else R=12; echo "price unknown, taking $R units per hour"; fi
echo "RATE $S: $R units per hour (account ${A:-?}, other sessions $O)"
if [ -n "$UNITS" ]; then
  T=$(awk "BEGIN{printf \"%d\", $UNITS / $R * 3600}"); echo $T > /tmp/tenzo-colab-scratch/lim_$S
  echo "RATE $S: limit $UNITS units = $T s"
fi
systemctl --user stop colab-wd-$S.timer 2>/dev/null; systemctl --user reset-failed colab-wd-$S.service 2>/dev/null
systemd-run --user --unit=colab-wd-$S --setenv=PATH="$PATH" --on-active=$T "$(command -v colab)" stop -s "$S" || exit 4
x() { timeout $1 colab exec -s "$S" --timeout "$@" </dev/null 2>&1 | tail -15; }
x 90 --env WATCHDOG_S=$T -f $W/vm_watchdog.py | tee /tmp/tenzo-colab-scratch/boot_$S.log | grep -q "WATCHDOG OK" || { echo "NO VM WATCHDOG, stopping $S"; timeout 90 colab stop -s "$S" </dev/null; exit 6; }
x 900 --env COMMIT=$C -f $W/setup2.py | tee /tmp/tenzo-colab-scratch/boot_$S.log | grep -q "SETUP OK" || { echo "SETUP FAILED, stopping $S"; timeout 90 colab stop -s "$S" </dev/null; exit 5; }
P=/tmp/tenzo-colab-scratch/plan_$S.txt; cp $W/queues/$Q $P || exit 7      # per session: two may boot at once
for f in $W/queues/lib.sh $W/queues/plan_runner.sh $W/compat_check.py; do timeout 90 colab upload -s "$S" "$f" /content/queues/$(basename "$f") </dev/null 2>&1 | tail -1 & done; wait
timeout 90 colab upload -s "$S" $P /content/queues/plan.txt </dev/null 2>&1 | tail -1
for f in da11_gates.py da13_gates.py da14_card.py da12_gates.py da12_prep.py da17_check.py da16_check.py da18_check.py da17c.py; do timeout 90 colab upload -s "$S" $W/queues/$f /content/queues/$f </dev/null 2>&1 | tail -1; done
case $Q in plan_da17*)      # FLORES-200 dev and devtest, the laptop's own archive (checked on the VM by sha256)
  echo 'import os; os.makedirs("/content/flores", exist_ok=True)' > /tmp/tenzo-colab-scratch/mk_$S.py; x 60 -f /tmp/tenzo-colab-scratch/mk_$S.py
  timeout 600 colab upload -s "$S" ~/tenzo-refs/datasets/flores200/flores200_dataset.tar.gz /content/flores/flores200_dataset.tar.gz </dev/null 2>&1 | tail -1;;
plan_da16b*)      # D-A16b: the first base's document list (hashes only, outside git; checked on the VM by sha256)
  echo 'import os; os.makedirs("/content/da16b/prior", exist_ok=True)' > /tmp/tenzo-colab-scratch/mk_$S.py; x 60 -f /tmp/tenzo-colab-scratch/mk_$S.py
  timeout 600 colab upload -s "$S" ~/tenzo-refs/bits-raw/_colab_da16/prior_docs/docs_sha256.json /content/da16b/prior/docs_sha256.json </dev/null 2>&1 | tail -1;; esac
if [ -z "$LEAN" ]; then      # LEAN=1: an order that needs neither llama.cpp build (D-A11)
cp ~/tenzo-refs/long-raw/colab/llamacpp_build_t4_7b923e6.tar.gz /tmp/tenzo-colab-scratch/build_t4.tar.gz
cp ~/tenzo-refs/bits-raw/_builds/ggufkl_build_t4_b218050.tar.gz /tmp/tenzo-colab-scratch/build_kl_t4.tar.gz
for f in $W/queues/{cpu_builds,prep,gguf_build,needle_gguf,cure_build}.sh /tmp/tenzo-colab-scratch/build_t4.tar.gz /tmp/tenzo-colab-scratch/build_kl_t4.tar.gz; do timeout 400 colab upload -s "$S" "$f" /content/queues/$(basename "$f") </dev/null 2>&1 | tail -1 & done; wait
fi
# finished pairs of a model that a dead session left half done go back, so that they are skipped (RESUME="model.legacy32 ...")
for m in $RESUME; do echo "import os; os.makedirs('/content/bits/$m', exist_ok=True)" > /tmp/tenzo-colab-scratch/mk_$S.py; x 60 -f /tmp/tenzo-colab-scratch/mk_$S.py
  for f in ~/tenzo-refs/bits-raw/_colab/bits/$m/*; do timeout 180 colab upload -s "$S" "$f" /content/bits/$m/$(basename "$f") </dev/null 2>&1 | tail -1; done; done
# RESTORE="local_dir:/content/dir": finished pairs of a run that a dead session left half done go back (checked by sha256), so they are skipped.
# Three rounds; if they fail, the da14 line leaves the plan (no run on a partial restore) and the card goes to the other lines.
if [ -n "$RESTORE" ]; then
  l=${RESTORE%%:*}; r=${RESTORE#*:}; T_=/tmp/tenzo-colab-scratch; todo=$(cd "$l" && ls); : > $T_/restore_$S.log
  printf 'import os; os.makedirs("%s", exist_ok=True)\n' "$r" > $T_/mk_$S.py
  python3 -I - "$l" "$r" > $T_/chk_$S.py <<'P'
import hashlib, pathlib, sys
want = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in pathlib.Path(sys.argv[1]).iterdir() if p.is_file()}
print(f"import hashlib, pathlib\nwant = {want!r}\nd = pathlib.Path({sys.argv[2]!r})")
print('bad = [n for n, h in want.items() if not (d / n).exists() or hashlib.sha256((d / n).read_bytes()).hexdigest() != h]')
print('print("RESTORE BAD" if bad else "RESTORE OK", len(want), bad)')
P
  for try in 1 2 3; do
    x 60 -f $T_/mk_$S.py
    n=0; for f in $todo; do timeout 300 colab upload -s "$S" "$l/$f" "$r/$f" </dev/null 2>&1 | tail -1 & n=$((n+1)); [ $((n % 6)) = 0 ] && wait; done; wait
    x 90 -f $T_/chk_$S.py > $T_/restore_$S.log
    grep -a RESTORE $T_/restore_$S.log
    grep -q "RESTORE OK" $T_/restore_$S.log && break
    bad=$(grep -a 'RESTORE BAD' $T_/restore_$S.log | grep -oE '[A-Za-z0-9_]+\.(csv|npz|json)'); [ -n "$bad" ] && todo=$bad
  done
  if ! grep -q "RESTORE OK" $T_/restore_$S.log; then
    echo "RESTORE FAILED, da14 skipped"
    grep -vE '(^| )da14$' $P > $P.no_da14; mv $P.no_da14 $P
    timeout 90 colab upload -s "$S" $P /content/queues/plan.txt </dev/null 2>&1 | tail -1
  fi
fi
[ -z "$UNITS" ] || timeout 90 colab upload -s "$S" /tmp/tenzo-colab-scratch/lim_$S /content/queues/lim </dev/null 2>&1 | tail -1
# The queue's own files must be there and the runner must be up, or the card idles while billed (n12, 26 Dec: a hung
# `colab exec` lost the start and BOOT OK was still printed). plan_runner.sh holds a lock: a repeated start is harmless.
has() { timeout 90 colab ls -s "$S" $1 </dev/null 2>&1 | grep -qxF "$2"; }
give_up() { echo "$*, stopping $S"; timeout 90 colab stop -s "$S" </dev/null; exit 8; }
need="$W/queues/lib.sh:lib.sh $W/queues/plan_runner.sh:plan_runner.sh $P:plan.txt"; [ -z "$UNITS" ] || need="$need /tmp/tenzo-colab-scratch/lim_$S:lim"
case $Q in plan_da17c*)      # the driver needs the price, the balance (20 units stay) and, if given, ORDER="pair ..." for this session
  T_=/tmp/tenzo-colab-scratch; echo $R > $T_/rate_vm_$S
  timeout 60 colab usage </dev/null 2>&1 | grep -oE 'balance: [0-9.]+' | grep -oE '[0-9.]+' > $T_/balance_vm_$S
  [ -s $T_/balance_vm_$S ] || give_up "NO BALANCE"
  need="$need $T_/rate_vm_$S:rate $T_/balance_vm_$S:balance $W/queues/da17c.py:da17c.py"
  if [ -n "$ORDER" ]; then echo "$ORDER" > $T_/order_vm_$S; need="$need $T_/order_vm_$S:order"; fi;; esac
for e in $need; do
  for i in 1 2 3; do has /content/queues ${e#*:} && break; timeout 90 colab upload -s "$S" ${e%%:*} /content/queues/${e#*:} </dev/null 2>&1 | tail -1; done
  has /content/queues ${e#*:} || give_up "MISSING ${e#*:}"
done
case $Q in plan_da17p*)      # the preflight of core 46: its script and the two batch gates it copies
  for f in preflight_da17.py preflight_da17_prev.json; do
    for i in 1 2 3; do has /content/queues $f && break; timeout 90 colab upload -s "$S" $W/queues/$f /content/queues/$f </dev/null 2>&1 | tail -1; done
    has /content/queues $f || give_up "MISSING $f"; done;; esac
# TREE=local_dir (with TREE_TO=/content/dir): the mirrored results of a lost session go back before the queue starts, checked by sha256
if [ -n "$TREE" ]; then
  T_=/tmp/tenzo-colab-scratch
  tar -C "$TREE" --exclude='*.dl' -cf $T_/tree_$S.tar . || give_up "TREE TAR FAILED"
  h=$(sha256sum $T_/tree_$S.tar | cut -c1-64)
  timeout 900 colab upload -s "$S" $T_/tree_$S.tar /content/tree.tar </dev/null 2>&1 | tail -1
  cat > $T_/tree_$S.py <<P
import hashlib, pathlib, tarfile
assert hashlib.sha256(pathlib.Path("/content/tree.tar").read_bytes()).hexdigest() == "$h", "TREE BAD"
pathlib.Path("${TREE_TO:?}").mkdir(parents=True, exist_ok=True)
tarfile.open("/content/tree.tar").extractall("$TREE_TO", filter="data")
print("TREE OK", sum(1 for f in pathlib.Path("$TREE_TO").rglob("*") if f.is_file()), "files")
P
  x 120 -f $T_/tree_$S.py | tee $T_/tree_$S.log | grep -a "TREE OK" || give_up "TREE RESTORE FAILED"
fi
[ -n "$LEAN" ] || x 90 --env QUEUE=cpu_builds -f $W/bits_driver.py
for i in 1 2 3 4; do x 90 --env QUEUE=plan_runner -f $W/bits_driver.py; sleep 20; has /content plan.done && break; echo "queue not up, try $i"; done
has /content plan.done || give_up "QUEUE NOT STARTED"
systemctl --user reset-failed colab-collect-$S.service 2>/dev/null
systemd-run --user --unit=colab-collect-$S --setenv=PATH="$PATH" --property=MemoryMax=1G "$PWD/$W/collect_loop.sh" "$S" 240 plan_runner
echo "BOOT OK $S $Q $(date +%T)"
