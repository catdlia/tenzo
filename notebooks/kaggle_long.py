# Bits study (results/2026-12-22_bits/PLAN.md): runs scripts/bits_measure.py. CONFIG["lanes"] is a list of lanes that run in parallel (one GPU each on
# T4 x2; one lane on a CPU kernel); a lane is a list of argument strings that run one after another. Do not edit CONFIG here: scripts/kaggle_push.py fills it.
CONFIG = None  # filled by scripts/kaggle_push.py

import glob
import json
import os
import shutil
import subprocess
import sys
import threading
import time

REPO, SRC, OUT = "https://github.com/catdlia/tenzo.git", "/tmp/tenzo", "/kaggle/working"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
T0 = time.time()
RES = []


def say(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def out(cmd):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout.strip()


gpus = out("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null").splitlines()
say("GPUs:", gpus, "| CPU:", out("lscpu | grep -E 'Model name|^CPU\\(s\\)'"), "| RAM:", out("free -g | sed -n 2p"), "| disk:", out("df -h /tmp | tail -1"))
if CONFIG.get("need_gpus"):
    assert len(gpus) >= CONFIG["need_gpus"], gpus
subprocess.run(["git", "clone", "-q", "--filter=blob:none", REPO, SRC], check=True)
subprocess.run(["git", "-C", SRC, "checkout", "-q", CONFIG["commit"]], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", f"transformers=={CONFIG['transformers']}"], check=True)
versions = out(f"{sys.executable} -c \"import torch, transformers, numpy; print(torch.__version__, transformers.__version__, numpy.__version__)\"")
say("versions", versions)


def save():
    with open(f"{OUT}/kernel_meta.json", "w") as f:
        json.dump(dict(config=CONFIG, gpus=gpus, cpu=out("lscpu | grep 'Model name'"), versions=versions, results=RES, elapsed_s=round(time.time() - T0, 1)), f, indent=1)


def lane(i, jobs):
    for args in jobs:
        model = args.split("--model ")[1].split()[0]
        env = dict(os.environ, HF_HOME=f"/tmp/hf{i}", PYTHONPATH=f"{SRC}/python", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
        if gpus:
            env["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, range(len(gpus)))) if "--split" in args else str(i)
        argv = args.split()
        if "--model-dir" in argv:  # the mount point of a dataset differs between Kaggle sessions: look the slug up
            j = argv.index("--model-dir") + 1
            slug = argv[j].rstrip("/").split("/")[-1]
            hits = sorted(glob.glob(f"/kaggle/input/**/{slug}/**/config.json", recursive=True))
            say("model dir", argv[j], "->", hits)
            argv[j] = os.path.dirname(hits[0]) if hits else argv[j]
        cmd = [sys.executable, f"{SRC}/scripts/" + CONFIG.get("script", "bits_measure.py"), *argv, "--out", f"{OUT}/bits{i}" if CONFIG.get("lane_dirs") else f"{OUT}/bits"]      # lane_dirs: two lanes with parts of one model
        say("lane", i, "+", args)
        t = time.time()
        log = f"{OUT}/log_{i}_{model}.txt"
        with open(log, "a") as f:
            rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env).returncode
        lines = [x for x in open(log, errors="replace").read().replace("\r", "\n").splitlines() if "it/s" not in x and "B/s" not in x]
        open(log, "w").write("\n".join(x[-400:] for x in lines[-200:]) + "\n")
        RES.append(dict(lane=i, args=args, exit=rc, seconds=round(time.time() - t, 1)))
        say("lane", i, "exit", rc, model, RES[-1]["seconds"], "s |", " / ".join(lines[-3:])[-900:])
        shutil.rmtree(f"/tmp/hf{i}", ignore_errors=True)  # our own downloads of this kernel
        save()


ts = [threading.Thread(target=lane, args=(i, jobs)) for i, jobs in enumerate(CONFIG["lanes"])]
[t.start() for t in ts]
[t.join() for t in ts]
for p in sorted(glob.glob(f"{OUT}/bits*/*/meta.json")):
    m = json.load(open(p))
    say(p, "peak", m.get("peak_gb"), {k: v["ok"] for k, v in m.get("gates", {}).items()}, len(m.get("seconds", {})), "pieces")
sys.exit(0 if all(r["exit"] == 0 for r in RES) else 1)
