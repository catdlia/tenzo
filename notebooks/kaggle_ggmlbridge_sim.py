# T54 bridge (results/2026-12-19_ggmlbridge/PLAN.md): the `ggml:*` / `cmp:*` / existing schemes of tenzo.kv on FLORES-32 windows, HFRunner in the
# `legacy32` regime (bf16-valued weights, fp32 activations), CPU of a Kaggle kernel (no GPU quota). One kernel = one block of models; all schemes of
# a model run in the same kernel, in the order given. Do not edit CONFIG here: scripts/kaggle_push.py fills it from a job file and pushes.
CONFIG = None  # filled by scripts/kaggle_push.py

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


def out(cmd):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout.strip()


def save():
    with open(f"{OUT}/kernel_meta.json", "w") as f:
        json.dump(dict(config=CONFIG, cpu=out("lscpu | grep -E 'Model name|^CPU\\(s\\)|Flags' | cut -c1-300"), results=RES,
                       elapsed_s=round(time.time() - T0, 1)), f, indent=1)


say("CPU:", out("lscpu | grep -E 'Model name|^CPU\\(s\\)'"), "| RAM:", out("free -g | sed -n 2p"), "| disk:", out("df -h /tmp | tail -1"))
subprocess.run(["git", "clone", "-q", REPO, SRC], check=True)
subprocess.run(["git", "-C", SRC, "checkout", "-q", CONFIG["commit"]], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", f"transformers=={CONFIG['transformers']}"], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", SRC], check=True)
RES["versions"] = out(f"{sys.executable} -c \"import torch, transformers, numpy; print(torch.__version__, transformers.__version__, numpy.__version__)\"")
say("versions", RES["versions"])

for m in CONFIG["models"]:
    name = m["name"]
    out_dir = f"{OUT}/sim/{name}.cpu.{m.get('dtype', 'legacy32')}"
    os.makedirs(out_dir, exist_ok=True)
    t1 = time.time()
    try:
        cmd = [sys.executable, "-m", "tenzo.kv.cli", "--model", m["repo"], "--name", name, "--device", "cpu", "--dtype", m.get("dtype", "legacy32"),
               "--threads", "4", "--schemes", ",".join(m["schemes"]), "--out", out_dir, "--chunk", str(m.get("chunk", 8))]
        if m.get("revision"):
            cmd += ["--revision", m["revision"]]
        if m.get("max_windows"):
            cmd += ["--max-windows", str(m["max_windows"])]
        for lang, p in m["ids"].items():
            cmd += ["--ids", f"{lang}={SRC}/{p}"]
        sh(cmd, log=f"{out_dir}/run.log")
        RES[name] = dict(done=True, seconds=round(time.time() - t1, 1))
    except Exception:  # noqa: BLE001
        RES[name] = dict(error=traceback.format_exc()[-1500:], seconds=round(time.time() - t1, 1))
        say("ERROR", name, RES[name]["error"])
    finally:
        shutil.rmtree("/tmp/hf", ignore_errors=True)  # temporary Kaggle environment: our own downloads
        log = f"{out_dir}/run.log"
        if os.path.exists(log):  # keep the tail only (progress bars)
            lines = open(log, errors="replace").read().splitlines()
            open(log, "w").write("\n".join(l[-300:] for l in lines[-80:]) + "\n")
        save()
sys.exit(0 if all(v.get("done") for k, v in RES.items() if k != "versions") else 1)
