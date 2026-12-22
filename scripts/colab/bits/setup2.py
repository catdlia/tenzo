"""VM setup, second version: one clone at one pinned commit of claude/2026-12-22-bits, for the whole life of the VM
(no queue file checks anything out, so queues cannot disturb each other).  COMMIT comes from --env."""
import os
import subprocess

C = os.environ["COMMIT"]
assert len(C) == 40, C


def sh(cmd, cwd=None):
    print("+", cmd, flush=True)
    r = subprocess.run(cmd, shell=True, cwd=cwd, capture_output=True, text=True)
    print((r.stdout + r.stderr)[-600:], flush=True)
    if r.returncode:
        raise SystemExit(f"exit {r.returncode}: {cmd}")


if not os.path.exists("/content/tenzo/.git"):
    sh("git clone -q --filter=blob:none https://github.com/catdlia/tenzo.git /content/tenzo")
sh(f"git checkout -q {C}", cwd="/content/tenzo")
sh("pip install -q transformers==5.14.1")
for d in ("hf", "bits", "queues", "bits_markers", "smoke", "compat"):
    os.makedirs(f"/content/{d}", exist_ok=True)
sh("git rev-parse HEAD; free -g | sed -n 2p; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader", cwd="/content/tenzo")
print("SETUP OK")
