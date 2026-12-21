# T54 mechanism, block 3 pre-score constants (results/2026-12-22_mechanism/PLAN.md): Qwen2.5-1.5B layer-0 bias profile on WikiText calibration.
# CPU kernel, 0 GPU hours. Do not edit CONFIG here: scripts/kaggle_push.py fills it from a job file.
CONFIG = None  # filled by scripts/kaggle_push.py

import json
import os
import subprocess
import sys
import time

REPO, SRC, OUT = "https://github.com/catdlia/tenzo.git", "/tmp/tenzo", "/kaggle/working"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
T0 = time.time()

say = lambda *a: print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)
subprocess.run(["git", "clone", "-q", REPO, SRC], check=True)
subprocess.run(["git", "-C", SRC, "checkout", "-q", CONFIG["commit"]], check=True)
for cmd in ([sys.executable, "-m", "pip", "install", "-q", f"transformers=={CONFIG['transformers']}"],
            [sys.executable, "-m", "pip", "install", "-q", "pyarrow"]):
    say("+", " ".join(cmd)); subprocess.run(cmd, check=True)
os.makedirs(f"{OUT}/block3", exist_ok=True)
rc = subprocess.run([sys.executable, f"{SRC}/scripts/mechanism_profile.py", "--out", f"{OUT}/block3/qwen_bias_profile.json"],
                    env=dict(os.environ, PYTHONPATH=f"{SRC}/python"), check=False).returncode
with open(f"{OUT}/kernel_meta.json", "w") as f:
    json.dump(dict(config=CONFIG, results=dict(rc=rc), elapsed_s=round(time.time() - T0, 1)), f, indent=1)
sys.exit(rc)
