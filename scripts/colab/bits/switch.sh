#!/bin/bash
# Between two orders: collect everything from session OLD, release it, then try "GPU:plan ..." as session NEW.
# OLD is stopped only after every file of the finished work is here with the right sha256.
#   switch.sh OLD NEW "<GPU:plan list>" "<plan line that must have ended>"
cd "$(dirname "$0")/../../.." || exit 3
W=scripts/colab/bits; O=$1; N=$2; L=/tmp/tenzo-colab-scratch/logs/$O.log; t=/tmp/tenzo-colab-scratch/sw.log
for i in $(seq 60); do
  timeout 60 colab download -s $O /content/bits_run.log $t </dev/null >/dev/null 2>&1
  grep -aE "^PLAN END [0-9:]+ rc=[0-9]+ " $t | grep -qF "$4" && break
  sleep 20; [ $i = 60 ] && { echo "never ended: $4"; exit 1; }
done
grep -aF "$4" $t | grep -a '^PLAN END' | tail -1; cp $t $L
systemctl --user stop colab-collect-$O.service
maps="--map /content/cure=$HOME/tenzo-refs/long-raw/colab/cure --map /content/wq_siblings=$HOME/tenzo-refs/bits-raw/_colab_wq_siblings/bits --map /content/gguf_kl=$HOME/tenzo-refs/bits-raw/_colab_gguf_pilot1 --map /content/gguf_kl2=$HOME/tenzo-refs/bits-raw/_colab_gguf --map /content/noise=$HOME/tenzo-refs/critic-raw/noise --map /content/noise_check=$HOME/tenzo-refs/critic-raw/noise_check --map /content/needle=$HOME/tenzo-refs/long-raw/colab/needle --map /content/wq=$HOME/tenzo-refs/bits-raw/_colab_wq/bits"
for i in 1 2 3; do timeout 600 python3 $W/collect_tree.py --session $O $maps && ok=1 && break; sleep 5; done
[ -n "$ok" ] || { echo "not everything collected: $O stays alive"; systemd-run --user --unit=colab-collect-$O --setenv=PATH="$PATH" $PWD/$W/collect_loop.sh $O 240 plan_runner; exit 2; }
timeout 90 colab stop -s $O </dev/null | tail -1; systemctl --user stop "colab-wd*-$O.timer"
SLEEP=300 exec $W/alloc.sh $N "$3" 36000 b551507d6ee74450305530b76934a45b98acfc6c plan_t4b.txt
