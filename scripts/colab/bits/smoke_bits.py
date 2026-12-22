"""Smoke of the BITS job on the Colab VM (COLAB_JOB.md section 2, word for word). Run via:
colab exec -s c5b --timeout 1200 -f smoke_bits.py
Must end with ALL DONE; the gates (eager_max_abs_dlp <= 1e-3, |eager_mean_kl| <= 1e-8) are read from
/content/smoke/gemma-2-9b-it.legacy32/meta.json after the run by the agent (and printed here)."""
import json
import os
import subprocess

env = dict(os.environ, PYTHONPATH="python", HF_HOME="/content/hf", OUT="/content/bits")
r = subprocess.run("python scripts/bits_measure.py --model gemma-2-9b-it --langs eng,ukr --stage flores "
                   "--max-windows 1 --out /content/smoke", shell=True, cwd="/content/tenzo", env=env)
print("SMOKE exit", r.returncode)
mp = "/content/smoke/gemma-2-9b-it.legacy32/meta.json"
if os.path.exists(mp):
    m = json.load(open(mp))
    gates = {k: m.get(k) for k in ("eager_max_abs_dlp", "eager_mean_kl", "peak_gb")}
    print("smoke meta gates:", gates)
else:
    print("smoke meta not found:", mp)
