#!/usr/bin/env python3
"""E13-L (results/2026-12-19_e13_large/PLAN_E13L.md): put the zip of one model (unpacked into a NEW directory) into the result tree.

    collect_e13_large.py --src <unpacked dir with <model>-e13l/ and build_meta.json> --model qwen2.5-14b [--run results/2026-12-19_e13_large]

Copies scores (`scores/e13l/<model>.cuda-a100[-rotoff].q8_0/`), validation (V1, trimmed logs) and meta; refuses to overwrite; deletes nothing.
"""
import argparse
import json
import pathlib
import shutil


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--run", default="results/2026-12-19_e13_large")
    a = ap.parse_args()
    src, run, m = pathlib.Path(a.src), pathlib.Path(a.run), a.model
    ms = src / f"{m}-e13l"
    assert ms.is_dir(), ms
    for d in sorted((ms / "scores").glob("*/*")):
        dst = run / "scores" / d.parent.name / d.name
        assert not dst.exists(), f"{dst} exists: refusing to overwrite"
        shutil.copytree(d, dst)
    vdst = run / "validation" / m
    assert not vdst.exists(), f"{vdst} exists: refusing to overwrite"
    shutil.copytree(ms / "validation", vdst)
    (run / "meta").mkdir(parents=True, exist_ok=True)
    (run / "meta" / f"{m}.json").write_text(json.dumps(json.loads((ms / "meta.json").read_text()), indent=1) + "\n")
    if (src / "build_meta.json").exists() and not (run / "build_meta.json").exists():
        shutil.copy2(src / "build_meta.json", run / "build_meta.json")
    print("collected", m, sorted(p.name for p in (run / "scores" / "e13l").iterdir()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
