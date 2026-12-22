# Runs CONFIG["cmds"] (shell lines, one after another) in a checkout of the repository; {SRC} and {OUT} are replaced. Do not edit CONFIG here.
CONFIG = None  # filled by scripts/kaggle_push.py

import json
import os
import subprocess
import sys
import time

SRC, OUT, T0 = "/tmp/tenzo", "/kaggle/working", time.time()
os.environ.update(PYTHONDONTWRITEBYTECODE="1", HF_HOME="/tmp/hfhome", PYTHONPATH=f"{SRC}/python")
subprocess.run(["git", "clone", "-q", "--filter=blob:none", "https://github.com/catdlia/tenzo.git", SRC], check=True)
subprocess.run(["git", "-C", SRC, "checkout", "-q", CONFIG["commit"]], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", f"transformers=={CONFIG['transformers']}"], check=True)
res = []
for c in CONFIG["cmds"]:
    c = c.replace("{SRC}", SRC).replace("{OUT}", OUT)
    t = time.time()
    print(f"[{t - T0:.0f}s] $ {c}", flush=True)
    res.append(dict(cmd=c, exit=subprocess.run(c, shell=True).returncode, seconds=round(time.time() - t, 1)))
    json.dump(res, open(f"{OUT}/kernel_meta.json", "w"), indent=1)
    if res[-1]["exit"]:
        break
sys.exit(res[-1]["exit"])
