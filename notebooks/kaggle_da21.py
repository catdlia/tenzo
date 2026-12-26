# D-A21 Kaggle T4x2 runner: executes CONFIG["commands"] (bits_da21.py measure / memory-probe) in a clean clone.
# CONFIG is filled by the job pusher (scripts/kaggle_push-style); do not edit CONFIG here.
CONFIG = None  # filled by scripts/kaggle_push.py

import json, os, pathlib, subprocess, sys, time

REPO, SRC, OUT = "https://github.com/catdlia/tenzo.git", "/tmp/tenzo", "/kaggle/working"
T0 = time.time()

def say(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)

def run(cmd):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout.strip()

gpus = run("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null").splitlines()
say("GPUs:", gpus, "| disk:", run("df -h /tmp | tail -1"))
if CONFIG.get("need_gpus"):
    assert len(gpus) >= CONFIG["need_gpus"], gpus
subprocess.run(["git", "clone", "-q", "--filter=blob:none", REPO, SRC], check=True)
subprocess.run(["git", "-C", SRC, "checkout", "-q", CONFIG["commit"]], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", f"transformers=={CONFIG['transformers']}"], check=True)
if CONFIG.get("repo"):
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub"], check=True)
        from huggingface_hub import snapshot_download
    say("download", CONFIG["repo"], CONFIG["revision"], "-> /tmp/model")
    snapshot_download(repo_id=CONFIG["repo"], revision=CONFIG["revision"], local_dir="/tmp/model",
                      allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "*.jinja"])
versions = run(f"{sys.executable} -c \"import torch, transformers, numpy; print(torch.__version__, transformers.__version__, numpy.__version__)\"")
say("versions", versions)
results = []
for i, cmd in enumerate(CONFIG.get("commands", [])):
    env = dict(os.environ, PYTHONPATH=f"{SRC}/python:{SRC}/scripts", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    log = pathlib.Path(OUT) / f"da21_{i}.log"
    say("command", i, "+", cmd)
    t = time.time()
    with open(log, "w") as f:
        rc = subprocess.run(cmd, shell=True, cwd=SRC, stdout=f, stderr=subprocess.STDOUT, env=env).returncode
    tail = "\n".join(log.read_text(errors="replace").splitlines()[-20:])
    say("command", i, "exit", rc, round(time.time() - t, 1), "s |", tail[-1200:])
    results.append(dict(command=cmd, exit=rc, seconds=round(time.time() - t, 1)))
pathlib.Path(OUT, "kernel_meta.json").write_text(json.dumps(dict(config=CONFIG, gpus=gpus, versions=versions, results=results), indent=1))
sys.exit(0 if all(r["exit"] == 0 for r in results) else 1)
