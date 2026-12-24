#!/bin/bash
# After a session is READY: both watchdogs, setup, queue upload, detached driver, laptop collector.
#   boot.sh <session> <watchdog seconds> <commit> <plan file in queues/, e.g. plan_l4.txt>
# A running plan is changed with:  colab upload -s <session> <file> /content/queues/plan.txt
cd "$(dirname "$0")/../../.." || exit 3
W=scripts/colab/bits; S=$1; T=$2; C=$3; Q=$4
systemctl --user stop colab-wd-$S.timer 2>/dev/null; systemctl --user reset-failed colab-wd-$S.service 2>/dev/null
systemd-run --user --unit=colab-wd-$S --setenv=PATH="$PATH" --on-active=$T "$(command -v colab)" stop -s "$S" || exit 4
x() { timeout $1 colab exec -s "$S" --timeout "$@" </dev/null 2>&1 | tail -15; }
x 90 --env WATCHDOG_S=$T -f $W/vm_watchdog.py | tee /tmp/tenzo-colab-scratch/boot_$S.log | grep -q "WATCHDOG OK" || { echo "NO VM WATCHDOG, stopping $S"; timeout 90 colab stop -s "$S" </dev/null; exit 6; }
x 900 --env COMMIT=$C -f $W/setup2.py | tee /tmp/tenzo-colab-scratch/boot_$S.log | grep -q "SETUP OK" || { echo "SETUP FAILED, stopping $S"; timeout 90 colab stop -s "$S" </dev/null; exit 5; }
cp $W/queues/$Q /tmp/tenzo-colab-scratch/plan.txt || exit 7
for f in $W/queues/lib.sh $W/queues/plan_runner.sh $W/compat_check.py /tmp/tenzo-colab-scratch/plan.txt; do timeout 90 colab upload -s "$S" "$f" /content/queues/$(basename "$f") </dev/null 2>&1 | tail -1 & done; wait
for f in da11_gates.py da13_gates.py; do timeout 90 colab upload -s "$S" $W/queues/$f /content/queues/$f </dev/null 2>&1 | tail -1; done
if [ -z "$LEAN" ]; then      # LEAN=1: an order that needs neither llama.cpp build (D-A11)
cp ~/tenzo-refs/long-raw/colab/llamacpp_build_t4_7b923e6.tar.gz /tmp/tenzo-colab-scratch/build_t4.tar.gz
cp ~/tenzo-refs/bits-raw/_builds/ggufkl_build_t4_b218050.tar.gz /tmp/tenzo-colab-scratch/build_kl_t4.tar.gz
for f in $W/queues/{cpu_builds,prep,gguf_build,needle_gguf,cure_build}.sh /tmp/tenzo-colab-scratch/build_t4.tar.gz /tmp/tenzo-colab-scratch/build_kl_t4.tar.gz; do timeout 400 colab upload -s "$S" "$f" /content/queues/$(basename "$f") </dev/null 2>&1 | tail -1 & done; wait
fi
# finished pairs of a model that a dead session left half done go back, so that they are skipped (RESUME="model.legacy32 ...")
for m in $RESUME; do echo "import os; os.makedirs('/content/bits/$m', exist_ok=True)" > /tmp/tenzo-colab-scratch/mk.py; x 60 -f /tmp/tenzo-colab-scratch/mk.py
  for f in ~/tenzo-refs/bits-raw/_colab/bits/$m/*; do timeout 180 colab upload -s "$S" "$f" /content/bits/$m/$(basename "$f") </dev/null 2>&1 | tail -1; done; done
[ -n "$LEAN" ] || x 90 --env QUEUE=cpu_builds -f $W/bits_driver.py
x 90 --env QUEUE=plan_runner -f $W/bits_driver.py
systemctl --user reset-failed colab-collect-$S.service 2>/dev/null
systemd-run --user --unit=colab-collect-$S --setenv=PATH="$PATH" --property=MemoryMax=1G "$PWD/$W/collect_loop.sh" "$S" 240 plan_runner
echo "BOOT OK $S $Q $(date +%T)"
