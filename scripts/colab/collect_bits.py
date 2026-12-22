#!/usr/bin/env python3
"""Laptop side of the BITS collection (COLAB_JOB.md section 7): from the unpacked zip keep only *.csv, meta.json and
lstar.json (npz stay outside the repository in ~/tenzo-refs/bits-raw/_colab/bits/), refuse to overwrite, refuse files
above 5 MB (owner's rule). The whole unpacked tree is copied to the bits-raw dir first (separate step, not this script).

    collect_bits.py --src <unpacked dir with <model>.legacy32.../ dirs> [--run results/2026-12-22_bits_colab]
"""
import argparse
import pathlib
import shutil

ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True)
ap.add_argument("--run", default="results/2026-12-22_bits_colab")
ap.add_argument("--only", default="", help="copy only this directory name (skip the rest); keeps refusals local")
a = ap.parse_args()
src, run = pathlib.Path(a.src), pathlib.Path(a.run)
n = 0
for d in sorted(p for p in src.iterdir() if p.is_dir() and "." in p.name):
    if a.only and d.name != a.only:
        continue
    dst = run / "bits" / d.name
    assert not dst.exists(), f"{dst} exists: refusing to overwrite"
    for f in sorted(d.rglob("*")):
        if f.is_file() and (f.suffix == ".csv" or f.name in ("meta.json", "lstar.json")):
            assert f.stat().st_size < 5 * 2**20, f"{f} is above 5 MB"
            rel = f.relative_to(d)
            (dst / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, dst / rel)
            n += 1
print("copied", n, "files into", run / "bits")
