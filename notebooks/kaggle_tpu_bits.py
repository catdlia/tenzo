# TPU port of the bits study (results/2026-12-22_tpu/PLAN.md): runs scripts/bits_measure_tpu.py.
# CONFIG["lanes"] is a list of lanes; lanes run in parallel (normally one TPU chip per lane), each lane is a list of
# argument strings run one after another. Do not edit CONFIG here: the pusher fills it.
CONFIG = None  # filled by the pusher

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


def out(cmd):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout.strip()


def say(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


say("CPU:", out("nproc"), "| RAM:", out("free -g | sed -n 2p"), "| disk:", out("df -h /tmp | tail -1"))
subprocess.run(["git", "clone", "-q", "--filter=blob:none", REPO, SRC], check=True)
subprocess.run(["git", "-C", SRC, "checkout", "-q", CONFIG["commit"]], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", f"transformers=={CONFIG['transformers']}"], check=True)
say("versions", out(f"{sys.executable} -c \"import torch, transformers, numpy; print(torch.__version__, transformers.__version__, numpy.__version__)\""))


def save():
    with open(f"{OUT}/kernel_meta.json", "w") as f:
        json.dump(dict(config=CONFIG, results=RES, elapsed_s=round(time.time() - T0, 1)), f, indent=1)


def lane(i, jobs):
    for args in jobs:
        model = args.split("--model ")[1].split()[0]
        env = dict(os.environ, HF_HOME=f"/tmp/hf{i}", PYTHONPATH=f"{SRC}/python", PJRT_DEVICE="TPU")
        if CONFIG.get("chip_per_lane", True):
            env["TENZO_TPU_CHIP"] = str(i)
        for k, v in CONFIG.get("env", {}).items():
            env[k] = str(v)
        argv = args.split()
        cmd = [sys.executable, f"{SRC}/scripts/bits_measure_tpu.py", *argv, "--out", f"{OUT}/bits"]
        say("lane", i, "+", args, "chip", env.get("TENZO_TPU_CHIP"))
        t = time.time()
        log = f"{OUT}/log_{i}_{model}.txt"
        with open(log, "a") as f:
            rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env).returncode
        lines = [x for x in open(log, errors="replace").read().replace("\r", "\n").splitlines() if "it/s" not in x and "B/s" not in x]
        open(log, "w").write("\n".join(x[-400:] for x in lines[-200:]) + "\n")
        RES.append(dict(lane=i, args=args, exit=rc, seconds=round(time.time() - t, 1), chip=env.get("TENZO_TPU_CHIP")))
        say("lane", i, "exit", rc, model, RES[-1]["seconds"], "s |", " / ".join(lines[-3:])[-900:])
        shutil.rmtree(f"/tmp/hf{i}", ignore_errors=True)
        save()


ts = [threading.Thread(target=lane, args=(i, jobs)) for i, jobs in enumerate(CONFIG["lanes"])]
[t.start() for t in ts]
[t.join() for t in ts]
for p in sorted(__import__("glob").glob(f"{OUT}/bits/*/meta.json")):
    say(p, {k: (v["seconds"], v.get("eager_max_abs_dlp"), v.get("eager_mean_kl"), v.get("pad_len")) for k, v in json.load(open(p))["runs"].items()})
sys.exit(0 if all(r["exit"] == 0 for r in RES) else 1)
