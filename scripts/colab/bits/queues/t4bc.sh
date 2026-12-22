# chain on the live T4: t4c starts when t4b has ended
while [ ! -e /content/bits_markers/t4b.done ] && kill -0 "$(cat /content/bits_markers/t4b.pid)" 2>/dev/null; do sleep 20; done
bash /content/queues/t4c.sh
echo "rc=$? end" > /content/bits_markers/t4bc.done
