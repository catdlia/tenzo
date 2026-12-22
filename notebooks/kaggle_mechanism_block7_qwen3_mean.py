# T54 mechanism, block 7 tasks 3-4 (PLAN §11.3-11.4): mean-key subtraction scheme M and Greek diagnostics, Qwen3-1.7B CPU.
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
sh([sys.executable, "-m", "pip", "install", "-q", "pyarrow"])
m = CONFIG["model"]
mean_dir = f"{OUT}/block7/mean_key/{m['name']}"
greek_dir = f"{OUT}/block7/greek"
for d in (mean_dir, greek_dir):
    os.makedirs(d, exist_ok=True)
cmd = [sys.executable, f"{SRC}/scripts/mechanism_block7_mean.py", "--model", m["name"], "--out", mean_dir,
       "--device", CONFIG.get("device", "cpu"), "--dtype", CONFIG.get("dtype", "legacy32"),
       "--threads", str(CONFIG.get("threads", 4)), "--chunk", str(CONFIG.get("chunk", 8))]
if CONFIG.get("device_map"):
    cmd += ["--device-map", str(CONFIG["device_map"])]
say("mean-key ...")
with open(f"{mean_dir}/run.log", "w") as f:
    rc1 = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=dict(os.environ, PYTHONPATH=f"{SRC}/python")).returncode
say("mean-key rc", rc1)
rc2 = None
if CONFIG.get("with_greek", True):
    cmd2 = [sys.executable, f"{SRC}/scripts/mechanism_block7_greek.py", "--model", m["name"], "--out", greek_dir,
            "--device", CONFIG.get("device", "cpu"), "--dtype", CONFIG.get("dtype", "legacy32"),
            "--threads", str(CONFIG.get("threads", 4))]
    with open(f"{greek_dir}/run.log", "w") as f:
        rc2 = subprocess.run(cmd2, stdout=f, stderr=subprocess.STDOUT, env=dict(os.environ, PYTHONPATH=f"{SRC}/python")).returncode
    say("greek rc", rc2)
with open(f"{OUT}/kernel_meta.json", "w") as f:
    json.dump(dict(config=CONFIG, results=dict(rc_mean=rc1, rc_greek=rc2),
                   tail_mean=open(f"{mean_dir}/run.log", errors="replace").read()[-2000:],
                   tail_greek=open(f"{greek_dir}/run.log", errors="replace").read()[-1500:] if rc2 is not None else "",
                   elapsed_s=round(time.time() - T0, 1)), f, indent=1)
sys.exit(0 if rc1 == 0 and (rc2 in (None, 0)) else 1)
