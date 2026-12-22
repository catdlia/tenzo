# T54 mechanism, block 7 task 4 (PLAN §11.4): Greek diagnostics Qwen3-1.7B CPU.
CONFIG = None  # filled by scripts/kaggle_push.py

import json
import os
import subprocess
import sys
import time

REPO, SRC, OUT = "https://github.com/catdlia/tenzo.git", "/tmp/tenzo", "/kaggle/working"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["HF_HOME"] = "/tmp/hf"
T0 = time.time()


def say(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def sh(cmd):
    say("+", " ".join(cmd))
    if subprocess.run(cmd, env=dict(os.environ, PYTHONPATH=f"{SRC}/python")).returncode:
        raise RuntimeError(f"exit: {cmd}")


say("CPU:", subprocess.run("lscpu | grep -E 'Model name|^CPU\\(s\\)' | cut -c1-200", shell=True, capture_output=True, text=True).stdout.strip(),
    "| RAM:", subprocess.run("free -g | sed -n 2p", shell=True, capture_output=True, text=True).stdout.strip())
sh(["git", "clone", "-q", REPO, SRC])
sh(["git", "-C", SRC, "checkout", "-q", CONFIG["commit"]])
sh([sys.executable, "-m", "pip", "install", "-q", f"transformers=={CONFIG['transformers']}"])
sh([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", SRC])
out_dir = f"{OUT}/block7/greek"
os.makedirs(out_dir, exist_ok=True)
cmd = [sys.executable, f"{SRC}/scripts/mechanism_block7_greek.py", "--model", CONFIG.get("model", "qwen3-1.7b"),
       "--out", out_dir, "--device", CONFIG.get("device", "cpu"), "--dtype", CONFIG.get("dtype", "legacy32"),
       "--threads", str(CONFIG.get("threads", 4)), "--n-windows", str(CONFIG.get("n_windows", 16)),
       "--langs", CONFIG.get("langs", "en,el")]
log = f"{out_dir}/run.log"
with open(log, "w") as f:
    rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=dict(os.environ, PYTHONPATH=f"{SRC}/python")).returncode
with open(f"{OUT}/kernel_meta.json", "w") as f:
    json.dump(dict(config=CONFIG, rc=rc, tail=open(log, errors="replace").read()[-2000:], elapsed_s=round(time.time() - T0, 1)), f, indent=1)
say("rc", rc)
sys.exit(rc)
