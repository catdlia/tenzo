# Runs the lines of /content/queues/plan.txt one by one, each once, in a fresh shell after lib.sh. The file is read again
# before every line, so uploading a new plan.txt changes what comes next without touching what runs now.
exec 8>/content/plan.lock; flock -n 8 || { echo "PLAN runner is already up"; exit 0; }      # one runner per machine
P=/content/queues/plan.txt; D=/content/plan.done; touch $D; idle=0
while [ ! -e /content/plan.stop ]; do
  l=$(grep -v '^#' $P | grep . | grep -vxF -f $D | head -1)
  if [ -z "$l" ]; then idle=$((idle+1)); [ $idle -gt 20 ] && break; sleep 30; continue; fi
  idle=0; echo "PLAN START $(date +%T) $l"
  bash -c ". /content/queues/lib.sh; $l"; r=$?
  echo "$l" >> $D; echo "PLAN END $(date +%T) rc=$r $l"
done
echo "rc=0 end" > /content/bits_markers/plan_runner.done
