# D-A7 (results/2026-12-22_support/PLAN.md, section 12): runs scripts/gguf_kl.py. CONFIG["steps"] is a list of argument strings that run one after another.
# Do not edit CONFIG here: scripts/kaggle_push.py fills it from a job file and pushes.
CONFIG = None  # filled by scripts/kaggle_push.py

import json
import os
import subprocess
import sys
import time

SRC, OUT, T0, RES = "/tmp/tenzo", "/kaggle/working", time.time(), []
os.environ.update(PYTHONDONTWRITEBYTECODE="1", HF_HOME="/tmp/hf", PYTHONPATH=f"{SRC}/scripts:{SRC}/python")
print(subprocess.run("lscpu | grep -E 'Model name|^CPU\\(s\\)'; free -g | sed -n 2p; df -h /tmp | tail -1", shell=True, capture_output=True, text=True).stdout, flush=True)
print(subprocess.run("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader", shell=True, capture_output=True, text=True).stdout, flush=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", f"transformers=={CONFIG['transformers']}"], check=True)
subprocess.run(["git", "clone", "-q", "--filter=blob:none", "https://github.com/catdlia/tenzo.git", SRC], check=True)
subprocess.run(["git", "-C", SRC, "checkout", "-q", CONFIG["commit"]], check=True)
for s in CONFIG["steps"]:
    t = time.time()
    argv = s.split()
    rc = subprocess.run([sys.executable, f"{SRC}/scripts/gguf_kl.py", *argv, "--work", "/tmp/w", *(["--out", f"{OUT}/gguf"] if argv[0] == "run" else [])]).returncode
    RES.append(dict(args=s, exit=rc, seconds=round(time.time() - t, 1)))
    json.dump(dict(config=CONFIG, results=RES, elapsed_s=round(time.time() - T0, 1)), open(f"{OUT}/kernel_meta.json", "w"), indent=1)
    print(RES[-1], flush=True)
    if rc and argv[0] == "build":
        break
sys.exit(any(r["exit"] for r in RES))
