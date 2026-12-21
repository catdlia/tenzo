# T54 mechanism, block 3 (results/2026-12-22_mechanism/PLAN.md): reverse shift R_t c in healthy models, layer 0, K=q4_0 V=f16, rot on.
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
    "| disk /tmp:", subprocess.run("df -h /tmp | tail -1", shell=True, capture_output=True, text=True).stdout.strip(),
    "| input:", sorted(os.listdir("/kaggle/input")) if os.path.isdir("/kaggle/input") else [])
assert smi and all("T4" in g for g in smi), f"expected T4, got {smi}"
sh(["git", "clone", "-q", REPO, SRC])
sh(["git", "-C", SRC, "checkout", "-q", CONFIG["commit"]])
for cmd in ([sys.executable, "-m", "pip", "install", "-q", f"transformers=={CONFIG['transformers']}"],
            [sys.executable, "-m", "pip", "install", "-q", "pyarrow", "safetensors"]):
    sh(cmd)
sh([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", SRC])

results = []
for m in CONFIG["models"]:
    name = m["name"]
    out_dir = f"{OUT}/block3/{name}"
    os.makedirs(out_dir, exist_ok=True)
    log = f"{out_dir}/run.log"
    base = [sys.executable, f"{SRC}/scripts/mechanism_block3.py", "--name", name, "--repo", m["repo"], "--revision", m["revision"],
            "--device", "cuda", "--dtype", "fp32", "--threads", "2", "--out", out_dir]
    if m.get("local_model_dir"):
        base += ["--local-model-dir", m["local_model_dir"], "--local-model-sha256", m["local_model_sha256"]]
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
