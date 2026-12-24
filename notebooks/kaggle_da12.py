# D-A12 (results/2026-12-24_agy/PLAN_DA12.md): runs scripts/gguf_kl.py on Kaggle with disk-space selection.
# Do not edit CONFIG here: scripts/kaggle_push.py fills it from a job file and pushes.
CONFIG = None  # filled by scripts/kaggle_push.py

import json
import os
import pathlib
import shutil
import subprocess
import sys
import time

OUT, T0, RES = "/kaggle/working", time.time(), []
print(subprocess.run("lscpu | grep -E 'Model name|^CPU\\(s\\)'; free -g | sed -n 2p; df -h / /tmp /kaggle/working 2>/dev/null || df -h", shell=True, capture_output=True, text=True).stdout, flush=True)
print(subprocess.run("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader", shell=True, capture_output=True, text=True).stdout, flush=True)

# Pick writable scratch directory with maximum free space (NEVER /kaggle/working; 9B peaks ~43 GB).
candidates = []
for p in ("/kaggle/temp", "/tmp", "/var/tmp"):
    if os.path.isdir(p) and os.access(p, os.W_OK):
        free_gb = shutil.disk_usage(p).free / (1024 ** 3)
        candidates.append((free_gb, p))
assert candidates, "No writable scratch directory found"
candidates.sort(reverse=True)
best_free_gb, scratch = candidates[0]
print(f"Selected scratch={scratch} ({best_free_gb:.1f} GiB free); candidates={[(p, round(g, 1)) for g, p in candidates]}", flush=True)

def _write_failure_meta(out_dir: str, model: str, gpus: str | None, reason: str, attempts: int):
    meta_dir = pathlib.Path(out_dir) / "gguf" / f"{model}.cuda"
    meta_dir.mkdir(parents=True, exist_ok=True)
    meta_path = meta_dir / "meta.json"
    if not meta_path.is_file():
        meta = dict(
            model=model,
            device="cuda",
            gpus=gpus,
            failed_before_meta=True,
            attempts=attempts,
            gates={"pass": False, "failure_reason": reason},
        )
        meta_path.write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")


def _arg_val(argv: list[str], flag: str) -> str | None:
    return argv[argv.index(flag) + 1] if flag in argv and argv.index(flag) + 1 < len(argv) else None


need_gb = float(CONFIG.get("min_free_gb", 0))
if need_gb and best_free_gb < need_gb:
    reason = f"insufficient disk space in {scratch}: {best_free_gb:.1f} GiB < {need_gb:.1f} GiB required"
    for s in CONFIG["steps"]:
        argv = s.split()
        if argv[0] == "run" and "--smoke-text" not in argv and _arg_val(argv, "--model"):
            _write_failure_meta(OUT, _arg_val(argv, "--model"), _arg_val(argv, "--gpus") or "0", reason, attempts=0)
    raise SystemExit(reason)

SRC = f"{scratch}/tenzo"
WORK = f"{scratch}/w"
HF_HOME = f"{scratch}/hf"
pathlib.Path(WORK).mkdir(parents=True, exist_ok=True)
pathlib.Path(HF_HOME).mkdir(parents=True, exist_ok=True)
os.environ.update(PYTHONDONTWRITEBYTECODE="1", HF_HOME=HF_HOME, PYTHONPATH=f"{SRC}/scripts:{SRC}/python")

subprocess.run([sys.executable, "-m", "pip", "install", "-q", f"transformers=={CONFIG['transformers']}"], check=True)
subprocess.run(["git", "clone", "-q", "--filter=blob:none", "https://github.com/catdlia/tenzo.git", SRC], check=True)
subprocess.run(["git", "-C", SRC, "checkout", "-q", CONFIG["commit"]], check=True)

for s in CONFIG["steps"]:
    t = time.time()
    argv = s.split()
    is_combat_run = argv[0] == "run" and "--smoke-text" not in argv
    max_attempts = 2 if is_combat_run else 1
    rc = 1
    attempts = 0
    for attempts in range(1, max_attempts + 1):
        rc = subprocess.run([sys.executable, f"{SRC}/scripts/gguf_kl.py", *argv, "--work", WORK, *(["--out", f"{OUT}/gguf"] if argv[0] == "run" else [])]).returncode
        if rc == 0:
            break
        if attempts < max_attempts:
            print(f"Attempt {attempts}/{max_attempts} failed (exit={rc}) for: {s}; retrying once", flush=True)
    if rc != 0 and is_combat_run and _arg_val(argv, "--model"):
        _write_failure_meta(OUT, _arg_val(argv, "--model"), _arg_val(argv, "--gpus") or "0", f"crashed before meta.json (exit={rc}) after {attempts} attempts", attempts)
    RES.append(dict(args=s, exit=rc, attempts=attempts, seconds=round(time.time() - t, 1)))
    json.dump(dict(config=CONFIG, scratch=scratch, free_gb=round(best_free_gb, 1), results=RES, elapsed_s=round(time.time() - T0, 1)), open(f"{OUT}/kernel_meta.json", "w"), indent=1)
    print(RES[-1], flush=True)
    if rc and argv[0] == "build":
        for rem in CONFIG["steps"]:
            ra = rem.split()
            if ra[0] == "run" and "--smoke-text" not in ra and _arg_val(ra, "--model"):
                _write_failure_meta(OUT, _arg_val(ra, "--model"), _arg_val(ra, "--gpus") or "0", f"build failed (exit={rc})", attempts=0)
        break
sys.exit(any(r["exit"] for r in RES))
