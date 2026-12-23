#!/bin/bash
# after a restart of tenzo-l4: watcher, then engine KL (finished files are skipped), then the full queue
cd ~/fix; tmux new -d -s idlewatch "bash ~/fix/idle_watch.sh live"
tmux new -d -s fix "bash engine_plans.sh; exec bash vm_queue.sh"
