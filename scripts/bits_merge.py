#!/usr/bin/env python3
"""Collect kernel outputs into one tree: python scripts/bits_merge.py RAW_ALL KERNEL_DIR/bits ...  (hard links; meta.json runs are merged, npz sha256 checked)."""
import hashlib
import json
import os
import pathlib
import sys

dst = pathlib.Path(sys.argv[1])
for root in map(pathlib.Path, sys.argv[2:]):
    for mp in sorted(root.glob("*/meta.json")):
        new = json.loads(mp.read_text())
        if new["args"].get("max_windows"):
            continue                       # gate and replicate runs on a few windows
        d = dst / mp.parent.name
        d.mkdir(parents=True, exist_ok=True)
        old = json.loads((d / "meta.json").read_text()) if (d / "meta.json").exists() else None
        for k, run in new["runs"].items():
            npz = mp.parent / f"{k}.npz"
            assert hashlib.sha256(npz.read_bytes()).hexdigest() == run["npz_sha256"], npz
            run["device"] = new["info"].get("gpus", ["cpu"])[0]
            if old and k in old["runs"]:
                if old["runs"][k]["npz_sha256"] != run["npz_sha256"]:
                    print("kept the first of two runs:", d.name, k)
                continue
            for ext in ("npz", "csv"):
                if not (d / f"{k}.{ext}").exists():
                    os.link(mp.parent / f"{k}.{ext}", d / f"{k}.{ext}")
            if old:
                old["runs"][k] = run
        if (mp.parent / "lstar.json").exists():
            star = json.loads((d / "lstar.json").read_text()) if (d / "lstar.json").exists() else {}
            for k, v in json.loads((mp.parent / "lstar.json").read_text()).items():
                star.setdefault(k, v)
            (d / "lstar.json").write_text(json.dumps(star, indent=1) + "\n")
        (d / "meta.json").write_text(json.dumps(old or new, indent=1) + "\n")
        print(d.name, sorted((old or new)["runs"]))
