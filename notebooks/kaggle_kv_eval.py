# tenzo.kv on Kaggle GPU T4. Do not edit CONFIG here: scripts/kaggle_push.py fills it from a job file and pushes.
#
# The kernel clones the public repository at a given commit, installs `tenzo.kv`, runs the jobs (one queue per GPU)
# and leaves only score files, meta.json files and logs in /kaggle/working. Model weights and the clone stay in /tmp.
CONFIG = None  # filled by scripts/kaggle_push.py

import glob
import json
import os
import subprocess
import sys
import threading
import time

REPO = "https://github.com/catdlia/tenzo.git"
SRC, OUT = "/tmp/tenzo", "/kaggle/working"
os.environ["HF_HOME"] = "/tmp/hf"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
t_start = time.time()


def sh(*cmd):
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def secret_hf_token():
    """Optional: a Kaggle secret named HF_TOKEN. The value is never printed."""
    try:
        from kaggle_secrets import UserSecretsClient

        os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
        print("HF_TOKEN secret found")
    except Exception:  # noqa: BLE001
        print("no HF_TOKEN secret (not needed for non-gated models)")


smi = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True,
                     text=True, check=True).stdout.strip().splitlines()
print("GPUs:", smi)
assert smi and all("T4" in g for g in smi), f"expected Tesla T4, got {smi}"

sh("git", "clone", "-q", REPO, SRC)
sh("git", "-C", SRC, "checkout", "-q", CONFIG["commit"])
sh(sys.executable, "-m", "pip", "install", "-q", f"transformers=={CONFIG['transformers']}")
sh(sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", SRC)

hits = glob.glob("/kaggle/input/**/flores_windows_meta.json", recursive=True)
assert len(hits) == 1, f"dataset not found: {hits}"
DATA = os.path.dirname(hits[0])
results = []


def run_job(job, gpu, extra=()):
    out = os.path.join(OUT, job["out"])
    os.makedirs(out, exist_ok=True)
    args = [a.replace("{data}", DATA).replace("{out}", out).replace("{repo}", SRC) for a in job["args"]] + list(extra)
    env = dict(os.environ, PYTHONPATH=os.path.join(SRC, "python"))
    env["CUDA_VISIBLE_DEVICES"] = "0,1" if gpu is None else str(gpu)
    # jobs that share an output directory (H6: one per language group) must not share a log file
    shared = sum(j["out"] == job["out"] for j in CONFIG["jobs"]) > 1
    logfile = os.path.join(out, f"run_{job['name']}.log" if shared else "run.log")
    t0 = time.time()
    with open(logfile, "w") as log:
        rc = subprocess.run([sys.executable, *args], env=env, stdout=log, stderr=subprocess.STDOUT).returncode
    tail = open(logfile).read()[-3000:]
    print(f"=== {job['name']} gpu={gpu} exit={rc} {time.time() - t0:.0f}s\n{tail}", flush=True)
    return rc, tail, time.time() - t0


def worker(jobs, gpu):
    for job in jobs:
        rc, tail, dt = run_job(job, gpu)
        results.append(dict(name=job["name"], gpu=gpu, exit=rc, seconds=round(dt, 1), oom="out of memory" in tail))


jobs = CONFIG["jobs"]
if CONFIG.get("hf_secret"):
    secret_hf_token()
queues = [jobs[i::len(smi)] for i in range(len(smi))] if CONFIG.get("parallel", True) else [jobs]
threads = [threading.Thread(target=worker, args=(q, i)) for i, q in enumerate(queues) if q]
for t in threads:
    t.start()
for t in threads:
    t.join()

# a model that does not fit on one T4 is rerun on both, one job at a time, and the split is recorded in its meta.json
for r in [r for r in results if r["exit"] and r["oom"]]:
    job = next(j for j in jobs if j["name"] == r["name"])
    rc, tail, dt = run_job(job, None, ("--device-map", "auto"))
    results.append(dict(name=job["name"], gpu="0,1", exit=rc, seconds=round(dt, 1), device_map="auto"))

final = {r["name"]: r["exit"] for r in results}
freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout.splitlines()
with open(os.path.join(OUT, "kernel_meta.json"), "w") as f:
    json.dump(dict(config=CONFIG, gpus=smi, results=results, elapsed_s=round(time.time() - t_start, 1),
                   packages=[p for p in freeze if p.split("==")[0].lower() in
                             ("torch", "transformers", "tokenizers", "numpy", "safetensors", "huggingface_hub",
                              "huggingface-hub")]), f, indent=1)
print("results:", final, "elapsed %.0fs" % (time.time() - t_start))
if any(final.values()):
    sys.exit(1)
