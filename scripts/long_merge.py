#!/usr/bin/env python3
"""Joins the parts of one model measured by two processes (windows 0:12 and 12:24).  python scripts/long_merge.py PART1/<model> PART2/<model> --out DIR/<model>"""
import argparse
import json
import pathlib
import shutil

from long_measure import collect

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("parts", nargs="+", type=pathlib.Path)
ap.add_argument("--out", type=pathlib.Path, required=True)
a = ap.parse_args()
assert all(p.name == a.out.name for p in a.parts)
a.out.mkdir(parents=True)
M = [json.loads((p / "meta.json").read_text()) for p in a.parts]
for k in ("model", "revision", "tf32", "ids_group"):
    assert len({json.dumps(m[k]) for m in M}) == 1, k
for p in a.parts:
    for f in p.glob("*.npz"):
        assert not (a.out / f.name).exists(), f.name
        shutil.copy(f, a.out / f.name)
M[0]["gates"] = {k: v for m in M for k, v in m["gates"].items()}
M[0]["seconds"] = {k: v for m in M for k, v in m["seconds"].items()}
M[0]["parts"] = len(M)
assert all(v["ok"] for v in M[0]["gates"].values())
(a.out / "meta.json").write_text(json.dumps(M[0], indent=1) + "\n")
print("windows and languages", len(M[0]["seconds"]), "rows", collect(a.out))
