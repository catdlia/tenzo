"""Pack the finished model dirs of /content/bits into one zip and print its sha256. Run via:
    colab exec -s c5b --timeout 300 --env MODEL_KEY=<model> -f pack_bits.py
MODEL_KEY is the model name (e.g. pllum-8b); every /content/bits/<MODEL_KEY>.* directory is included
(base .legacy32, .rot1, .rot2 variants of the same model)."""
import glob
import hashlib
import os
import subprocess

key = os.environ["MODEL_KEY"]
OUT = "/content/bits"
dirs = sorted(glob.glob(f"{OUT}/{key}.*"))
assert dirs, f"no directories for {key} in {OUT}: {dirs}"
z = f"/content/bits_out_{key}.zip"
if os.path.exists(z):
    os.remove(z)
subprocess.run(f"zip -qr {z} " + " ".join(d[len(OUT) + 1:] for d in dirs), shell=True, cwd=OUT, check=True)
h = hashlib.sha256(open(z, "rb").read()).hexdigest()
print("sha256", h, os.path.getsize(z), "bytes", z, "| dirs:", [d[len(OUT) + 1:] for d in dirs])
