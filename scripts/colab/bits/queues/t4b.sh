# T4 chain after core_1 item 1 (cloud_1_night.txt, core_3, long_2). The pilot of long is cut after 3 h so that core_3 does not
# wait longer than that, then resumed (it continues from its files).
at() { [ -d /content/$2/.git ] || git clone -q --filter=blob:none https://github.com/catdlia/tenzo.git /content/$2; git -C /content/$2 checkout -q $1; }
M=/content/bits_markers
at 09f3e6f60f2893b0dbf1b919fdd3c635ea56f955 tenzo_long && at b551507d6ee74450305530b76934a45b98acfc6c tenzo_wq || { echo "CLONE FAILED"; exit 1; }
export HF_HOME=/content/hf PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
lo() { (cd /content/tenzo_long && PYTHONPATH=python timeout "$1" python scripts/long_measure.py --model llama-3.2-3b --ntrex /content/ntrex --out /content/long); }
lo 10800; r=$?; echo "rc=$r (124 = cut after 3 h)" > $M/longA1.done; echo "LONG A part 1 rc=$r"
TENZO=/content/tenzo_wq bash /content/queues/wq.sh
if [ $r -eq 124 ]; then lo 36000; r=$?; echo "rc=$r" > $M/longA2.done; echo "LONG A part 2 rc=$r"; fi
rm -rf /content/hf/hub/models--*
bash /content/queues/rp.sh
