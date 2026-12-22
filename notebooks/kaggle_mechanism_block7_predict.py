# T54 mechanism, block 7 task 1 (results/2026-12-22_mechanism/PLAN.md §11.1): layer-0 R_att prediction for 8 architectures
# (HTTP Range tensors only), with regression tests on Qwen2.5-3B and Qwen3-0.6B. CPU kernel, 0 GPU hours.
CONFIG = None  # filled by scripts/kaggle_push.py

import glob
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
    "| RAM:", subprocess.run("free -g | sed -n 2p", shell=True, capture_output=True, text=True).stdout.strip(),
    "| disk /tmp:", subprocess.run("df -h /tmp | tail -1", shell=True, capture_output=True, text=True).stdout.strip())
sh(["git", "clone", "-q", REPO, SRC])
sh(["git", "-C", SRC, "checkout", "-q", CONFIG["commit"]])
sh([sys.executable, "-m", "pip", "install", "-q", f"transformers=={CONFIG['transformers']}"])
sh([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", SRC])
hits = sorted(glob.glob("/kaggle/input/**/ggmlbridge_flores8_texts.json", recursive=True))
assert len(hits) == 1, f"texts dataset not found/unambiguous: {hits}"
os.makedirs(f"{OUT}/block7", exist_ok=True)
rc = subprocess.run([sys.executable, f"{SRC}/scripts/mechanism_block7_predict.py", "--texts", hits[0],
                     "--out", f"{OUT}/block7/prediction.json", "--regress"],
                    env=dict(os.environ, PYTHONPATH=f"{SRC}/python"), check=False).returncode
with open(f"{OUT}/kernel_meta.json", "w") as f:
    json.dump(dict(config=CONFIG, cpu=subprocess.run("lscpu | grep -E 'Model name|^CPU\\(s\\)' | cut -c1-300", shell=True, capture_output=True, text=True).stdout,
                   results=dict(rc=rc, texts=hits[0]), elapsed_s=round(time.time() - T0, 1)), f, indent=1)
say("rc", rc)
sys.exit(rc)
