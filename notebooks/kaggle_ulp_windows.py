# 32-window ULP perturbation runner on Kaggle (CPU or GPU): executes CONFIG["phases"],
# each phase is a list of jobs run in parallel one per available GPU (or sequentially on CPU).
# Do not edit CONFIG here: scripts/kaggle_push.py fills it from a job file and pushes.
CONFIG = None  # filled by scripts/kaggle_push.py

import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor

REPO, SRC, OUT = "https://github.com/catdlia/tenzo.git", "/tmp/tenzo", "/kaggle/working"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["HF_HOME"] = "/tmp/hf"
T0 = time.time()
RES = {"phases": []}


def say(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def out(cmd):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout.strip()


def save():
    with open(f"{OUT}/kernel_meta.json", "w") as f:
        json.dump(dict(config=CONFIG, cpu=out("lscpu | grep -E 'Model name|^CPU\\(s\\)'"),
                       gpus=out("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null").splitlines(),
                       ram=out("free -g | sed -n 2p"), results=RES,
                       elapsed_s=round(time.time() - T0, 1)), f, indent=1)


def run_job(job, gpu_id=None):
    name, model, corpus = job["name"], job["model"], job["corpus"]
    local = f"/tmp/hf_models/{model}"
    outdir = f"{OUT}/ulp_windows/{model}/{corpus}"
    log = f"{OUT}/logs/{name}.log"
    os.makedirs(f"{OUT}/logs", exist_ok=True)
    cmd = [sys.executable, f"{SRC}/results/2026-12-25_ds/da17/ulp_perturb_windows.py",
           "--model", model, "--model-dir", local, "--out", outdir,
           "--corpus", corpus, "--langs", job.get("langs", "eng,ukr,bul"),
           "--windows", job.get("windows", "0-31"), "--seeds", job.get("seeds", "0,1,2,3,4"),
           "--device", job.get("device", "cpu"),
           "--regime", job["regime"], "--threads", str(job.get("threads", 2))]
    if job.get("levels"):
        cmd += ["--levels", str(job["levels"])]
    else:
        cmd += ["--scheme", str(job.get("scheme", "u16"))]
    env = dict(os.environ, PYTHONPATH=f"{SRC}/python")
    if str(job.get("device", "cpu")).startswith("cuda") and gpu_id is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    say("run", name, "gpu", gpu_id, " ".join(cmd))
    t = time.time()
    with open(log, "a") as f:
        rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env).returncode
    if rc != 0:
        try:
            tail = open(log, errors="replace").read()[-3000:]
            say("ERROR tail", name, "\n" + tail)
            print(tail, flush=True)
        except Exception:
            pass
    rec = dict(name=name, model=model, corpus=corpus, device=job.get("device", "cpu"),
               gpu=gpu_id, exit=rc, seconds=round(time.time() - t, 1))
    meta_p = f"{outdir}/meta.json"
    if os.path.exists(meta_p):
        rec["complete"] = json.load(open(meta_p)).get("complete")
    say("done", name, rec)
    return rec


try:
    gpus = out("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null").splitlines()
    say("CPU:", out("lscpu | grep -E 'Model name|^CPU\\(s\\)'"), "| GPUs:", gpus,
        "| RAM:", out("free -g | sed -n 2p"), "| disk:", out("df -h /tmp | tail -1"))
    if CONFIG.get("need_gpus"):
        assert len(gpus) >= CONFIG["need_gpus"], gpus
    subprocess.run(["git", "clone", "-q", "--filter=blob:none", REPO, SRC], check=True)
    subprocess.run(["git", "-C", SRC, "checkout", "-q", CONFIG["commit"]], check=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", f"transformers=={CONFIG['transformers']}"], check=True)
    versions = out(f"{sys.executable} -c \"import torch, transformers, numpy; print(torch.__version__, transformers.__version__, numpy.__version__)\"")
    say("versions", versions)
    RES["versions"] = versions
    from huggingface_hub import snapshot_download
    # download each weight directory once before the phases
    models = {}
    for phase in CONFIG["phases"]:
        for job in phase:
            models[job["model"]] = (job["repo"], job["revision"])
    for model, (repo, rev) in models.items():
        local = f"/tmp/hf_models/{model}"
        t = time.time()
        say("download", model, repo, rev)
        snapshot_download(repo, revision=rev, local_dir=local,
                          allow_patterns=["*.safetensors", "*.json", "*.model", "*.txt"])
        RES.setdefault("downloads", {})[model] = round(time.time() - t, 1)
        save()
    for phase in CONFIG["phases"]:
        jobs = phase if isinstance(phase, list) else [phase]
        recs = []
        slots = min(len(gpus), len(jobs)) if any(str(j.get("device", "cpu")).startswith("cuda") for j in jobs) else 1
        if slots <= 1 or len(jobs) == 1:
            for j in jobs:
                gid = 0 if str(j.get("device", "cpu")).startswith("cuda") and gpus else None
                recs.append(run_job(j, gid))
        else:
            def worker(args):
                idx, j = args
                return run_job(j, idx % len(gpus))
            with ThreadPoolExecutor(max_workers=slots) as ex:
                recs = list(ex.map(worker, list(enumerate(jobs))))
        RES["phases"].append(recs)
        save()
    RES["done"] = all(r["exit"] == 0 and r.get("complete") is True
                      for ph in RES["phases"] for r in ph)
    if not RES["done"]:
        say("ERROR some jobs failed or are incomplete", RES["phases"])
except Exception:  # noqa: BLE001
    RES["error"] = traceback.format_exc()[-3000:]
    RES["done"] = False
    say("ERROR", RES["error"])
finally:
    save()
sys.exit(0 if RES.get("done") else 1)
