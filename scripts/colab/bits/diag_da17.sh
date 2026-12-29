#!/bin/bash
# core 43: the no-padding diagnostic of D-A17's batch gate on the first card given, nothing else; the session stops right after.
#   diag_da17.sh <session> "<GPUs in the order of the attempts>"
cd "$(dirname "$0")/../../.." || exit 3
W=scripts/colab/bits; S=$1; C=41df5a69e292e8d91cf63169cb4ec74dbd8bfd61; T=/tmp/tenzo-colab-scratch
A=$HOME/tenzo-refs/bits-raw/_colab_da17c_diag; mkdir -p "$A" $T
has() { timeout 60 colab sessions </dev/null 2>&1 | grep -qF "[$S]"; }
has && { echo "session $S exists already"; exit 1; }
export COLAB_CLI_ASSIGN_RETRIES=1
while :; do
  for g in $2; do
    o=$(timeout 400 colab new -s $S --gpu $g </dev/null 2>&1 | tail -3); echo "$(date +%T) $g: $(echo "$o" | tail -1 | cut -c1-110)"
    echo "$o" | grep -q READY && break 2
    has && { echo "session $S without READY, stopping it"; timeout 90 colab stop -s $S </dev/null 2>&1 | tail -1; }
  done
  sleep 20
done
stop() { timeout 90 colab stop -s $S </dev/null 2>&1 | tail -1; systemctl --user stop colab-wd-$S.timer 2>/dev/null
         echo "$(date +%T) stopped"; timeout 60 colab usage </dev/null 2>&1 | head -3; }
trap stop EXIT
timeout 60 colab usage </dev/null 2>&1 | head -3
systemctl --user stop colab-wd-$S.timer 2>/dev/null; systemctl --user reset-failed colab-wd-$S.service 2>/dev/null
systemd-run --user --unit=colab-wd-$S --setenv=PATH="$PATH" --on-active=1500 "$(command -v colab)" stop -s $S || exit 4
x() { timeout $1 colab exec -s $S --timeout "$@" </dev/null 2>&1 | tail -15; }
x 90 --env WATCHDOG_S=1400 -f $W/vm_watchdog.py | grep -q "WATCHDOG OK" || { echo "NO VM WATCHDOG"; exit 6; }
x 600 --env COMMIT=$C -f $W/setup2.py | tee $T/boot_$S.log | grep -q "SETUP OK" || { echo "SETUP FAILED"; exit 5; }
echo "$(date +%T) setup done"
echo 'import os; os.makedirs("/content/flores", exist_ok=True); os.makedirs("/content/diag", exist_ok=True)' > $T/mk_$S.py
x 60 -f $T/mk_$S.py
timeout 400 colab upload -s $S ~/tenzo-refs/datasets/flores200/flores200_dataset.tar.gz /content/flores/flores200_dataset.tar.gz </dev/null 2>&1 | tail -1
timeout 90 colab upload -s $S $W/queues/diag_nopad.py /content/queues/diag_nopad.py </dev/null 2>&1 | tail -1
cat > $T/run_$S.py <<'P'
import subprocess
cmd = ("cd /content/tenzo && export HF_HOME=/content/hf PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; "
       "{ pip install -q sacrebleu==2.6.0; for m in gemma-3-4b-pt gemma-2-9b-it; do "
       "python -u /content/queues/diag_nopad.py $m /content/diag/$m.json; echo rc=$? $m; done; } > /content/diag/diag.log 2>&1; "
       "touch /content/diag/done")
subprocess.Popen(cmd, shell=True, executable="/bin/bash", start_new_session=True)
print("STARTED")
P
x 90 -f $T/run_$S.py | grep -q STARTED || { echo "DIAG NOT STARTED"; exit 7; }
echo "$(date +%T) diagnostic started"
cat > $T/poll_$S.py <<'P'
import subprocess
print(subprocess.run("grep -aE '^DIAG|Error|Traceback|^rc=' /content/diag/diag.log | tail -n 8; test -e /content/diag/done && echo FINISHED",
                     shell=True, capture_output=True, text=True).stdout)
P
for i in $(seq 1 45); do
  o=$(x 80 -f $T/poll_$S.py); n=$(echo "$o" | grep -cE '^DIAG|^rc=|Error')
  [ "$n" != "${last:-0}" ] && { echo "$o" | grep -E '^DIAG|^rc=|Error' | tail -n $((n - ${last:-0})) | cut -c1-300; last=$n; }
  echo "$o" | grep -q FINISHED && break
  sleep 15
done
for f in gemma-3-4b-pt.json gemma-2-9b-it.json diag.log; do
  timeout 100 colab download -s $S /content/diag/$f "$A/$f.dl" </dev/null >/dev/null 2>&1 && mv "$A/$f.dl" "$A/$f" && echo "got $f" || echo "no $f"
done
echo "$(date +%T) END"
