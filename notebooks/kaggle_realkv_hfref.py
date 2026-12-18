# T53, amendment A2: HF base scores (tenzo.kv `fp`, `legacy` regime = bf16 weights, CPU) of the four Kaggle models on windows 0-3,
# for the V2 check of the llama.cpp CUDA f16/f16 scores. A CPU kernel: no GPU quota. Do not edit CONFIG here:
# scripts/kaggle_push.py fills it from a job file and pushes.
CONFIG = None  # filled by scripts/kaggle_push.py

import glob
import json
import os
import shutil
import subprocess
import sys
import time
import traceback

REPO = "https://github.com/catdlia/tenzo.git"
SRC, OUT = "/tmp/tenzo", "/kaggle/working"
os.environ["HF_HOME"] = "/tmp/hf"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
T0 = time.time()
RES: dict = {}


def say(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def sh(cmd, log=None):
    say("+", " ".join(cmd))
    f = open(log, "a") if log else None
    r = subprocess.run(cmd, stdout=f or None, stderr=subprocess.STDOUT if f else None, env=dict(os.environ, PYTHONPATH=f"{SRC}/python"))
    if f:
        f.close()
    if r.returncode:
        raise RuntimeError(f"exit {r.returncode}: {cmd}")


def save():
    with open(f"{OUT}/kernel_meta.json", "w") as f:
        json.dump(dict(config=CONFIG, results=RES, elapsed_s=round(time.time() - T0, 1)), f, indent=1)


say("CPU:", subprocess.run("lscpu | grep -E 'Model name|^CPU\\(s\\)'", shell=True, capture_output=True, text=True).stdout.strip(),
    "| RAM:", subprocess.run("free -g | sed -n 2p", shell=True, capture_output=True, text=True).stdout.strip())
subprocess.run(["git", "clone", "-q", REPO, SRC], check=True)
subprocess.run(["git", "-C", SRC, "checkout", "-q", CONFIG["commit"]], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", f"transformers=={CONFIG['transformers']}"], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", SRC], check=True)

for m in CONFIG["models"]:
    name = m["name"]
    out = f"{OUT}/hf_ref/{name}"
    os.makedirs(out, exist_ok=True)
    t1 = time.time()
    try:
        cmd = [sys.executable, "-m", "tenzo.kv.cli", "--model", m["repo"], "--name", name, "--device", "cpu", "--dtype", m.get("dtype", "legacy"),
               "--threads", "4", "--schemes", "fp", "--out", out, "--max-windows", "4", "--chunk", "4"]
        for lang, p in m["ids"].items():
            cmd += ["--ids", f"{lang}={SRC}/{p}"]
        sh(cmd, log=f"{out}/run.log")
        RES[name] = dict(done=True, seconds=round(time.time() - t1, 1))
    except Exception:  # noqa: BLE001
        RES[name] = dict(error=traceback.format_exc()[-1500:], seconds=round(time.time() - t1, 1))
        say("ERROR", name, RES[name]["error"])
    finally:
        shutil.rmtree("/tmp/hf", ignore_errors=True)  # temporary Kaggle environment: our own downloads
        log = f"{out}/run.log"
        if os.path.exists(log):  # keep the tail only (progress bars)
            lines = open(log, errors="replace").read().splitlines()
            open(log, "w").write("\n".join(l[-300:] for l in lines[-60:]) + "\n")
        save()
sys.exit(0 if all(v.get("done") for v in RES.values()) else 1)
