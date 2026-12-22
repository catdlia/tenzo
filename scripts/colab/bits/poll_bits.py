#!/usr/bin/env python3
"""Poll the BITS queues on the VM: tail of /content/bits_run.log, markers with exit codes, disk, GPU, and the queues
still running. Run via:  colab exec -s c5b --timeout 60 -f poll_bits.py"""
import glob
import os
import subprocess

print("== markers:")
for d in sorted(glob.glob("/content/bits_markers/*")):
    tag = os.path.basename(d).rsplit(".", 1)[0]
    if d.endswith(".done"):
        print(f"== {tag}: FINISHED exit={open(d).read().strip()}")
    elif d.endswith(".pid"):
        pid = open(d).read().strip()
        alive = os.path.exists(f"/proc/{pid}")
        print(f"== {tag}: RUNNING pid={pid} alive={alive}")
log = "/content/bits_run.log"
if os.path.exists(log):
    print("== bits_run.log tail:")
    print("".join(open(log, errors="replace").readlines()[-12:]), end="")
print("== out pairs so far:")
for p in sorted(glob.glob("/content/bits/*/*.npz")):
    pass
n = len(glob.glob("/content/bits/*/*.npz"))
print(f"   {n} npz files")
subprocess.run("df -h /content | tail -1; free -g | sed -n 2p; nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader",
               shell=True, check=False)
