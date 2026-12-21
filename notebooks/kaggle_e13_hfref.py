# E13 survey: HF reference for the V2-lite gate (base f16/f16 against tenzo.kv HFRunner, windows 0-1 eng/ukr, CPU only,
# 0 GPU quota). Copy of the T54 simulator kernel adapted for E13 ids, legacy32/fp32 regimes and the local T53 EuroLLM copy
# mounted from a private Kaggle dataset. Do not edit CONFIG here: scripts/kaggle_push_survey.py fills it from a job file.
CONFIG = None  # filled by scripts/kaggle_push.py

import glob
import hashlib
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
    r = subprocess.run(cmd, stdout=f or None, stderr=subprocess.STDOUT if f else None,
                       env=dict(os.environ, PYTHONPATH=f"{SRC}/python"))
    if f:
        f.close()
    if r.returncode:
        raise RuntimeError(f"exit {r.returncode}: {cmd}")


def out(cmd):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout.strip()


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(8 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def save():
    with open(f"{OUT}/kernel_meta.json", "w", encoding="utf-8") as f:
        json.dump(dict(config=CONFIG, cpu=out("lscpu | grep -E 'Model name|^CPU\\(s\\)|Flags' | cut -c1-300"),
                       results=RES, elapsed_s=round(time.time() - T0, 1)), f, indent=1)


say("CPU:", out("lscpu | grep -E 'Model name|^CPU\\(s\\)'"), "| RAM:", out("free -g | sed -n 2p"),
    "| disk:", out("df -h /tmp | tail -1"))
if os.path.isdir("/kaggle/input"):
    say("INPUT", sorted(os.listdir("/kaggle/input")))
subprocess.run(["git", "clone", "-q", REPO, SRC], check=True)
subprocess.run(["git", "-C", SRC, "checkout", "-q", CONFIG["commit"]], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", f"transformers=={CONFIG['transformers']}"], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", SRC], check=True)
RES["versions"] = out(f"{sys.executable} -c \"import torch, transformers, numpy; print(torch.__version__, transformers.__version__, numpy.__version__)\"")
say("versions", RES["versions"])

for m in CONFIG["models"]:
    name = m["name"]
    dtype = m.get("dtype", "legacy32")
    out_dir = f"{OUT}/hfref/{name}"
    os.makedirs(out_dir, exist_ok=True)
    t1 = time.time()
    try:
        model_arg = m["repo"]
        rev = m.get("revision")
        if m.get("local_model_dir"):
            cand = m["local_model_dir"]
            if not os.path.isdir(cand):
                hits = sorted(glob.glob("/kaggle/input/**/pytorch_model.bin", recursive=True))
                say("local model dir list:", sorted(glob.glob("/kaggle/input/*/*"))[:40], "| weight hits:", hits[:10])
                if len(hits) == 1:
                    cand = os.path.dirname(hits[0])
                else:
                    raise AssertionError(f"local model dir missing: {m['local_model_dir']}; hits={hits[:10]}")
            assert os.path.isdir(cand), f"local model dir missing: {cand}"
            for fn, exp in sorted(m.get("local_sha256", {}).items()):
                got = file_sha256(os.path.join(cand, fn))
                assert got == exp, f"local sha256 mismatch {fn}: {got} != {exp}"
            # transformers 5 prefers safetensors; materialise model.safetensors from the verified local pytorch_model.bin
            tmp_dir = f"/tmp/e13_local_{name}"
            shutil.rmtree(tmp_dir, ignore_errors=True)
            os.makedirs(tmp_dir, exist_ok=True)
            for fn in sorted(os.listdir(cand)):
                if fn.endswith(".json") or fn in ("tokenizer.model", "tokenizer.json"):
                    shutil.copy2(os.path.join(cand, fn), os.path.join(tmp_dir, fn))
            import torch
            from safetensors.torch import save_file
            sd = torch.load(os.path.join(cand, "pytorch_model.bin"), map_location="cpu", weights_only=True)
            save_file({k: v.contiguous() for k, v in sd.items()}, os.path.join(tmp_dir, "model.safetensors"))
            del sd
            model_arg = tmp_dir
            rev = None
            RES.setdefault(name, {})["local_model_dir"] = cand
            RES[name]["local_sha256"] = {fn: m["local_sha256"][fn] for fn in sorted(m.get("local_sha256", {}))}
        cmd = [sys.executable, "-m", "tenzo.kv.cli", "--model", model_arg, "--name", name, "--device", "cpu",
               "--dtype", dtype, "--threads", str(m.get("threads", 4)),
               "--schemes", ",".join(m["schemes"]), "--out", out_dir, "--chunk", str(m.get("chunk", 8))]
        if rev:
            cmd += ["--revision", rev]
        if m.get("max_windows"):
            cmd += ["--max-windows", str(m["max_windows"])]
        for lang, p in m["ids"].items():
            cmd += ["--ids", f"{lang}={SRC}/{p}"]
        sh(cmd, log=f"{out_dir}/run.log")
        RES[name] = dict(RES.get(name, {}), done=True, seconds=round(time.time() - t1, 1))
    except Exception:  # noqa: BLE001
        RES[name] = dict(RES.get(name, {}), error=traceback.format_exc()[-1500:], seconds=round(time.time() - t1, 1))
        say("ERROR", name, RES[name]["error"])
    finally:
        shutil.rmtree("/tmp/hf", ignore_errors=True)
        log = f"{out_dir}/run.log"
        if os.path.exists(log):
            lines = open(log, errors="replace").read().splitlines()
            lines = [l for l in lines if "Loading weights:" not in l and "\r" not in l]
            open(log, "w").write("\n".join(lines) + ("\n" if lines else ""))
        save()
sys.exit(0 if all(v.get("done") for k, v in RES.items() if k != "versions") else 1)
