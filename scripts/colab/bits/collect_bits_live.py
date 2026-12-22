#!/usr/bin/env python3
"""Incremental per-pair collector for BITS (lesson of the L4 session that died at ~14:30 with 5 finished krikri-8b
pairs on its disk: never leave a finished pair on the VM). Downloads every (model, pair) whose csv/npz is not yet on
the laptop, verifying each npz sha256 against the model's meta.json (the VM writes npz_sha256 per pair).

    collect_bits_live.py --model krikri-8b [--out ~/tenzo-refs/bits-raw/_colab/bits] [--keep /tmp/opencode/bits_dl]
Requires: colab on PATH; the session name c5b.
"""
import argparse
import hashlib
import json
import pathlib
import subprocess

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--variant", default="", help="directory suffix, e.g. .rot1 / .rot2 for the rotation runs")
ap.add_argument("--session", default="c5b")
ap.add_argument("--out", default=str(pathlib.Path.home() / "tenzo-refs/bits-raw/_colab/bits"))
ap.add_argument("--keep", default="/tmp/opencode/bits_dl")
a = ap.parse_args()
dirname = f"{a.model}.legacy32{a.variant}"
vm_dir = f"/content/bits/{dirname}"
dst = pathlib.Path(a.keep) / dirname
dst.mkdir(parents=True, exist_ok=True)


def dl(remote, local):
    r = subprocess.run(["colab", "download", "-s", a.session, remote, str(local)], capture_output=True, text=True,
                       timeout=300)
    ok = r.returncode == 0 and pathlib.Path(local).exists()
    return ok, (r.stdout + r.stderr).strip().splitlines()[-1] if (r.stdout + r.stderr).strip() else ""


meta_ok, last = dl(f"{vm_dir}/meta.json", dst / "meta.json")
if not meta_ok:
    print("meta.json not on the VM yet:", last)
    raise SystemExit(0)
meta = json.loads((dst / "meta.json").read_text())
got, missing = 0, []
for run, v in sorted(meta.get("runs", {}).items()):
    lg = run.split("_", 1)[1]
    h_meta = v.get("npz_sha256")
    npz, csv = dst / f"{run.split('_', 1)[0]}_{lg}.npz", dst / f"{run.split('_', 1)[0]}_{lg}.csv"
    corpus = run.split("_", 1)[0]
    if not npz.exists():
        ok, last = dl(f"{vm_dir}/{corpus}_{lg}.npz", npz)
        if not ok:
            missing.append((run, last))
            continue
    if not csv.exists():
        ok, last = dl(f"{vm_dir}/{corpus}_{lg}.csv", csv)
        if not ok:
            missing.append((run, last))
            continue
    h = hashlib.sha256(npz.read_bytes()).hexdigest()
    if h_meta and h != h_meta:
        print(f"SHA MISMATCH {corpus}_{lg}: {h} != {h_meta}")
        npz.unlink()  # a truncated download: fetch it again at the next pass
        missing.append((run, "sha mismatch"))
        continue
    got += 1
print(f"{dirname}: {got} pairs downloaded and sha-verified; {len(missing)} missing",
      [m[0] for m in missing])
if not missing and len(meta.get("runs", {})) > 0:
    full = pathlib.Path(a.out) / dirname
    full.mkdir(parents=True, exist_ok=True)
    for f in dst.iterdir():
        if f.name == "meta.json" and (full / f.name).exists():  # another session may have measured another corpus
            old = json.loads((full / f.name).read_text())
            both = set(old["runs"]) & set(meta["runs"])
            bad = [k for k in both if old["runs"][k]["npz_sha256"] != meta["runs"][k]["npz_sha256"]]
            assert not bad, f"{full}: other data already there for {bad}"
            (full / f.name).write_text(json.dumps({**meta, "runs": {**old["runs"], **meta["runs"]}}, indent=1) + "\n")
            continue
        if f.suffix in (".npz", ".csv") and f.stem not in meta["runs"]:
            continue
        pathlib.Path(full, f.name).write_bytes(f.read_bytes())
    print("all measured pairs mirrored to", full)
