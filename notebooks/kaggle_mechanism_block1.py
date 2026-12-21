# T54 mechanism, block 1 (results/2026-12-22_mechanism/PLAN.md): layer-0 tensor-only check of Qwen2.5 sizes and Qwen2-1.5B.
# CPU kernel (0 GPU hours). Do not edit CONFIG here: scripts/kaggle_push.py fills it from a job file and pushes.
CONFIG = None  # filled by scripts/kaggle_push.py

import glob
import json
import os
import subprocess
import sys
import time
import traceback

REPO, SRC, OUT = "https://github.com/catdlia/tenzo.git", "/tmp/tenzo", "/kaggle/working"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
T0 = time.time()


def say(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def sh(cmd):
    say("+", " ".join(cmd))
    r = subprocess.run(cmd, env=dict(os.environ, PYTHONPATH=f"{SRC}/python"))
    if r.returncode:
        raise RuntimeError(f"exit {r.returncode}: {cmd}")


say("CPU:", subprocess.run("lscpu | grep -E 'Model name|^CPU\\(s\\)' | cut -c1-200", shell=True, capture_output=True, text=True).stdout.strip(),
    "| RAM:", subprocess.run("free -g | sed -n 2p", shell=True, capture_output=True, text=True).stdout.strip(),
    "| disk /tmp:", subprocess.run("df -h /tmp | tail -1", shell=True, capture_output=True, text=True).stdout.strip())
sh(["git", "clone", "-q", REPO, SRC])
sh(["git", "-C", SRC, "checkout", "-q", CONFIG["commit"]])
sh([sys.executable, "-m", "pip", "install", "-q", f"transformers=={CONFIG['transformers']}"])
sh([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", SRC])
hits = sorted(glob.glob("/kaggle/input/**/ggmlbridge_flores8_texts.json", recursive=True))
assert len(hits) == 1, f"texts dataset not found/unambiguous: {hits}"
os.makedirs(f"{OUT}/block1", exist_ok=True)
rc = subprocess.run([sys.executable, f"{SRC}/scripts/mechanism_block1.py", "--texts", hits[0], "--out", f"{OUT}/block1/block1.json"],
                    env=dict(os.environ, PYTHONPATH=f"{SRC}/python"), check=False).returncode
with open(f"{OUT}/kernel_meta.json", "w") as f:
    json.dump(dict(config=CONFIG, cpu=subprocess.run("lscpu | grep -E 'Model name|^CPU\\(s\\)' | cut -c1-300", shell=True, capture_output=True, text=True).stdout,
                   results=dict(rc=rc, texts=hits[0]), elapsed_s=round(time.time() - T0, 1)), f, indent=1)
say("rc", rc)
sys.exit(rc)
