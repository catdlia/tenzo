# Colab gives one GPU session at a time (HTTP 412 on the second, 22 Dec 17:26), so order core_1 item 1 goes on the live
# T4 ahead of the rest of t4b (descriptive rotations). At the model-run boundary: granite rot1 done -> w1 -> t4b resumed
# (finished pairs are skipped) -> t4c. Own clone for the newer commit.
M=/content/bits_markers
git clone -q --filter=blob:none https://github.com/catdlia/tenzo.git /content/tenzo_w1 && git -C /content/tenzo_w1 checkout -q 67e79146761e7038282adfcc3fcfa2964f392d61
echo "clone rc=$?"
kill -- -"$(cat $M/t4bc.pid)"
while [ ! -e $M/t4b_granite-3.3-2brot1.done ] && kill -0 "$(cat $M/t4b.pid)" 2>/dev/null; do sleep 5; done
kill -- -"$(cat $M/t4b.pid)"; sleep 10
TENZO=/content/tenzo_w1 bash /content/queues/w1.sh
bash /content/queues/t4b.sh
bash /content/queues/t4c.sh
echo "rc=0 end" > $M/c5w1.done
