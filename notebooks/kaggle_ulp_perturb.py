# Full CPU ULP perturbation test on Kaggle CPU: runs results/2026-12-25_ds/da17/ulp_perturb_multi.py for the
# models listed in CONFIG["jobs"] (NTREX, window 0, 8 languages, original + 14 variants for u16 and u8).
# Do not edit CONFIG here: scripts/kaggle_push.py fills it from a job file and pushes.
CONFIG = None  # filled by scripts/kaggle_push.py

import glob
import json
import os
import shutil
import subprocess
import sys
import time
import traceback

REPO, SRC, OUT = "https://github.com/catdlia/tenzo.git", "/tmp/tenzo", "/kaggle/working"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["HF_HOME"] = "/tmp/hf"
T0 = time.time()
RES = {}


def say(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def out(cmd):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout.strip()


def save():
    with open(f"{OUT}/kernel_meta.json", "w") as f:
        json.dump(dict(config=CONFIG, cpu=out("lscpu | grep -E 'Model name|^CPU\\(s\\)'"), ram=out("free -g | sed -n 2p"),
                       disk=out("df -h /tmp | tail -1"), results=RES, elapsed_s=round(time.time() - T0, 1)), f, indent=1)


try:
    say("CPU:", out("lscpu | grep -E 'Model name|^CPU\\(s\\)'"), "| RAM:", out("free -g | sed -n 2p"),
        "| disk:", out("df -h /tmp | tail -1"))
    subprocess.run(["git", "clone", "-q", "--filter=blob:none", REPO, SRC], check=True)
    subprocess.run(["git", "-C", SRC, "checkout", "-q", CONFIG["commit"]], check=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", f"transformers=={CONFIG['transformers']}"], check=True)
    versions = out(f"{sys.executable} -c \"import torch, transformers, numpy; print(torch.__version__, transformers.__version__, numpy.__version__)\"")
    say("versions", versions)
    RES["versions"] = versions
    os.makedirs(f"{OUT}/ulp/logs", exist_ok=True)
    from huggingface_hub import snapshot_download

    for job in CONFIG["jobs"]:
        name = job["model"]
        local = f"/tmp/hf_models/{name}"
        log = f"{OUT}/ulp/logs/{name}.log"
        rec = dict(model=name, repo=job["repo"], revision=job["revision"], regime=job["regime"])
        RES[name] = rec
        save()
        try:
            t = time.time()
            say("download", name, job["repo"], job["revision"])
            snapshot_download(job["repo"], revision=job["revision"], local_dir=local,
                              allow_patterns=["*.safetensors", "*.json", "*.model", "*.txt"])
            rec["download_s"] = round(time.time() - t, 1)
            save()
            cmd = [sys.executable, f"{SRC}/results/2026-12-25_ds/da17/ulp_perturb_multi.py",
                   "--model", name, "--model-dir", local, "--out", f"{OUT}/ulp",
                   "--langs", job.get("langs", "eng,ukr,deu,pol,ces,bul,tur,ell"),
                   "--corpus", job.get("corpus", "ntrex"),
                   "--regime", job["regime"],
                   "--max-tokens", str(job.get("max_tokens", 0)),
                   "--threads", str(job.get("threads", 4)),
                   "--rows", str(job.get("rows", 8)),
                   "--seeds", job.get("seeds", "0,1,2,3,4")]
            say("run", " ".join(cmd))
            t = time.time()
            env = dict(os.environ, PYTHONPATH=f"{SRC}/python")
            with open(log, "a") as f:
                rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env).returncode
            rec["exit"] = rc
            rec["run_s"] = round(time.time() - t, 1)
            res_p = f"{OUT}/ulp/{name}.json"
            if os.path.exists(res_p):
                d = json.load(open(res_p))
                rec.update(complete=d.get("complete"), seconds=d.get("seconds"),
                           max_abs_delta_change_u16=d.get("max_abs_delta_change_u16"),
                           max_abs_delta_change_u8=d.get("max_abs_delta_change_u8"),
                           max_abs_delta_change=d.get("max_abs_delta_change"))
            say("done", name, rec)
        except Exception:  # noqa: BLE001
            rec["error"] = traceback.format_exc()[-3000:]
            say("ERROR", name, rec["error"])
        finally:
            shutil.rmtree(local, ignore_errors=True)
            save()
    RES["done"] = True
except Exception:  # noqa: BLE001
    RES["error"] = traceback.format_exc()[-3000:]
    say("ERROR", RES["error"])
finally:
    save()
sys.exit(0 if RES.get("done") else 1)
