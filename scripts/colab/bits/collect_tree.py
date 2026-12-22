#!/usr/bin/env python3
"""Mirror whole result trees of one session (orders of other agents), every file checked by sha256.

    collect_tree.py --session c5b --map /content/long=~/tenzo-refs/long-raw/long [--map ...]
Exit 1 while something is missing. A file that changed on the VM is replaced here, nothing is ever deleted."""
import argparse
import hashlib
import json
import os
import pathlib
import subprocess

HERE = pathlib.Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--session", required=True)
ap.add_argument("--map", action="append", required=True)
a = ap.parse_args()
maps = {k: pathlib.Path(v).expanduser() for k, v in (m.split("=", 1) for m in a.map)}
r = subprocess.run(["colab", "exec", "-s", a.session, "--timeout", "100", "--env", "TREES=" + ",".join(maps), "-f", str(HERE / "vm_manifest.py")],
                   capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=130)
i = r.stdout.find("MANIFEST")
if i < 0:
    raise SystemExit("no manifest: " + (r.stdout + r.stderr)[-200:])
man = json.loads(r.stdout[i + 8:].replace("\n", ""))
new, bad = 0, []
for f, h in man.items():
    root = next(k for k in maps if f.startswith(k + "/"))
    dst = maps[root] / f[len(root) + 1:]
    if dst.exists() and hashlib.sha256(dst.read_bytes()).hexdigest() == h:
        continue
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".dl")
    subprocess.run(["colab", "download", "-s", a.session, f, str(tmp)], capture_output=True, stdin=subprocess.DEVNULL, timeout=200)
    if tmp.exists() and hashlib.sha256(tmp.read_bytes()).hexdigest() == h:
        os.replace(tmp, dst)
        new += 1
    else:
        bad.append(f)
print(f"trees: {len(man)} files on the VM, {new} new here, {len(bad)} not yet {bad[:3]}")
raise SystemExit(1 if bad else 0)
