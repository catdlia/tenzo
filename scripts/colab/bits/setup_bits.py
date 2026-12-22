"""Setup of the BITS job on the Colab VM (COLAB_JOB.md section 1, word for word, no experiment file touched).
Run via: colab exec -s c5b --timeout 600 -f setup_bits.py"""
import os
import subprocess


def sh(cmd, cwd=None):
    print("+", cmd, flush=True)
    r = subprocess.run(cmd, shell=True, cwd=cwd, check=False)
    if r.returncode:
        raise SystemExit(f"exit {r.returncode}: {cmd}")


sh("git clone --filter=blob:none https://github.com/catdlia/tenzo.git /content/tenzo")
sh("git checkout b792594862c4aa5147677ef07938246d1240c52b", cwd="/content/tenzo")
sh("pip install -q transformers==5.14.1")
for d in ("/content/hf", "/content/bits", "/content/queues", "/content/bits_markers", "/content/smoke"):
    os.makedirs(d, exist_ok=True)
print("GIT HEAD:", subprocess.run("git rev-parse HEAD", shell=True, cwd="/content/tenzo", capture_output=True, text=True).stdout.strip())
print("SETUP OK")
