# T54 mechanism, block 4 (results/2026-12-22_mechanism/PLAN.md): 8 E13 languages, 0.5B/1.5B/3B, rot on, base + A0/A1/A6.
# GPU T4 kernel (fp32). Do not edit CONFIG here: scripts/kaggle_push.py fills it from a job file.
CONFIG = None  # filled by scripts/kaggle_push.py

import json
import os
import subprocess
import sys
import time

REPO, SRC, OUT = "https://github.com/catdlia/tenzo.git", "/tmp/tenzo", "/kaggle/working"
os.environ["HF_HOME"] = "/tmp/hf"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
T0 = time.time()


def say(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def sh(cmd):
    say("+", " ".join(cmd))
    if subprocess.run(cmd).returncode:
        raise RuntimeError(f"exit: {cmd}")


smi = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip().splitlines()
say("GPUs:", smi, "| RAM:", subprocess.run("free -g | sed -n 2p", shell=True, capture_output=True, text=True).stdout.strip(),
    "| disk /tmp:", subprocess.run("df -h /tmp | tail -1", shell=True, capture_output=True, text=True).stdout.strip())
assert smi and all("T4" in g for g in smi), f"expected T4, got {smi}"
sh(["git", "clone", "-q", REPO, SRC])
sh(["git", "-C", SRC, "checkout", "-q", CONFIG["commit"]])
sh([sys.executable, "-m", "pip", "install", "-q", f"transformers=={CONFIG['transformers']}"])
sh([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", SRC])

results = []
for m in CONFIG["models"]:
    name = m["name"]
    out_dir = f"{OUT}/block4/{name}"
    os.makedirs(out_dir, exist_ok=True)
    log = f"{out_dir}/run.log"
    base = [sys.executable, f"{SRC}/scripts/mechanism_block4.py", "--name", name, "--repo", m["repo"], "--revision", m["revision"],
            "--device", "cuda", "--dtype", "fp32", "--threads", "2", "--out", out_dir]
    t1 = time.time()
    with open(log, "w") as f:
        rc = subprocess.run(base, stdout=f, stderr=subprocess.STDOUT, env=dict(os.environ, PYTHONPATH=f"{SRC}/python")).returncode
    tail = open(log, errors="replace").read()[-3000:]
    entry = dict(name=name, exit=rc, seconds=round(time.time() - t1, 1))
    if rc and "out of memory" in tail.lower():
        say("OOM; retry with --device-map auto")
        t2 = time.time()
        with open(log, "a") as f:
            rc = subprocess.run(base + ["--device-map", "auto"], stdout=f, stderr=subprocess.STDOUT, env=dict(os.environ, PYTHONPATH=f"{SRC}/python")).returncode
        entry.update(exit=rc, seconds=round(time.time() - t1, 1), retried_device_map_auto=True, retry_seconds=round(time.time() - t2, 1))
        tail = open(log, errors="replace").read()[-3000:]
    entry["tail"] = tail
    results.append(entry)
    with open(f"{OUT}/kernel_meta.json", "w") as f:
        json.dump(dict(config=CONFIG, gpus=smi, results=results, elapsed_s=round(time.time() - T0, 1)), f, indent=1)
say("results:", [(r["name"], r["exit"], r["seconds"]) for r in results])
sys.exit(0 if all(r["exit"] == 0 for r in results) else 1)
