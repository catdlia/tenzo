#!/usr/bin/env python3
"""Rule 4 of T54: the existing schemes of tenzo.kv give BYTE-IDENTICAL score files after the edits of python/tenzo/kv (ggml_quant.py, the additive
`_set_prerope` branch of HFRunner.set_scheme, the import in __init__.py). The 'before' files (results/2026-12-19_ggmlbridge/rule4/before_<regime>/) were
taken at commit 7ff41cc, before any edit. This script re-runs the same command (Qwen2.5-0.5B from the local HF cache, 2 windows EN/UK of the committed
FLORES-32 Qwen ids, schemes fp,tenzo_int8,S2,S3,S9,S3+s4r32,S3V4,KV8:S3, 3 threads, regimes legacy32 and legacy) into a scratch directory and compares
every score file with `cmp`. Writes results/2026-12-19_ggmlbridge/rule4/rule4_check.json. Exit 1 on any difference.

    python3 scripts/ggmlbridge_rule4_check.py --scratch DIR   (run with the memory limits of the laptop rules, e.g. under systemd-run -p MemoryMax=1800M)
"""
import argparse
import filecmp
import json
import os
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
SCHEMES = "fp,tenzo_int8,S2,S3,S9,S3+s4r32,S3V4,KV8:S3"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scratch", required=True)
    a = ap.parse_args()
    scratch = pathlib.Path(a.scratch)
    res = {"command": f"python -m tenzo.kv.cli --model Qwen/Qwen2.5-0.5B --name qwen2.5-0.5b --dtype <regime> --device cpu --threads 3 --local-files-only "
                      f"--schemes {SCHEMES} --ids en=results/2026-11-24_agent2/H3/flores_qwen_en.ids --ids uk=results/2026-11-24_agent2/H3/flores_qwen_uk.ids --max-windows 2 --fresh",
           "before_commit": "7ff41cc", "regimes": {}}
    ok = True
    for reg in ("legacy32", "legacy"):
        out = scratch / f"after_{reg}"
        env = dict(os.environ, PYTHONPATH=str(ROOT / "python"), HF_HUB_OFFLINE="1")
        cmd = [sys.executable, "-m", "tenzo.kv.cli", "--model", "Qwen/Qwen2.5-0.5B", "--name", "qwen2.5-0.5b", "--dtype", reg, "--device", "cpu",
               "--threads", "3", "--local-files-only", "--schemes", SCHEMES,
               "--ids", f"en={ROOT}/results/2026-11-24_agent2/H3/flores_qwen_en.ids", "--ids", f"uk={ROOT}/results/2026-11-24_agent2/H3/flores_qwen_uk.ids",
               "--max-windows", "2", "--out", str(out), "--fresh"]
        r = subprocess.run(cmd, env=env, cwd=ROOT, capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-2000:]
        before = ROOT / f"results/2026-12-19_ggmlbridge/rule4/before_{reg}"
        files = sorted(p.name for p in before.glob("*.txt"))
        diff = [f for f in files if not (out / f).exists() or not filecmp.cmp(before / f, out / f, shallow=False)]
        res["regimes"][reg] = dict(files=len(files), identical=len(files) - len(diff), different=diff)
        ok &= not diff and len(files) == 16
    res["byte_identical"] = bool(ok)
    (ROOT / "results/2026-12-19_ggmlbridge/rule4/rule4_check.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res["regimes"]), "BYTE-IDENTICAL" if ok else "DIFFERENT")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
