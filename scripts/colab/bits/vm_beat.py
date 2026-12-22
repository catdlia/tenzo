import subprocess
print(subprocess.run("tail -n 1 /content/bits_run.log; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader", shell=True, capture_output=True, text=True).stdout[-300:])
