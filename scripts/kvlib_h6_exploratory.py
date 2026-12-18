#!/usr/bin/env python3
"""H6, EXPLORATORY and POST HOC (defined after the H6 scores were seen; it decides nothing, the verdict stays with PLAN.md).

Accuracy loss measured against the headroom above chance: share_lost(L, s) = (acc_fp - acc_s) / (acc_fp - 0.25).
Paired bootstrap over questions, 10 000 resamples, seed 0 (the same indices as `analyze`), all languages together.

    python scripts/kvlib_h6_exploratory.py --dir results/2026-12-18_kvlib/h6/qwen2.5-1.5b
"""
import argparse
import json
import pathlib

import numpy as np

CHANCE, BOOT = 0.25, 10000
LANGS = ["en", "uk", "pl", "bg", "cs"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    d = pathlib.Path(ap.parse_args().dir)
    corr, skipped = {}, []
    for scheme in ("fp", "S3_s4r32", "S3V4_s4r32"):
        for lang in LANGS:
            path = d / f"{scheme}_{lang}.tsv"
            if not path.exists():    # e.g. S3V4 was not scored for pl/bg/cs on Qwen2.5-7B (amendment A3-b)
                skipped.append(path.name)
                continue
            rows = [ln.split("\t") for ln in path.read_text().splitlines()]
            corr[(scheme, lang)] = np.array([r[1] == r[2] for r in rows], dtype=np.float64)
    n = len(corr[("fp", "en")])
    idx = np.random.default_rng(0).integers(0, n, size=(BOOT, n))
    boot = {k: v[idx].mean(axis=1) for k, v in corr.items()}

    def share(get, scheme, lang):
        return (get("fp", lang) - get(scheme, lang)) / (get("fp", lang) - CHANCE)

    point = lambda s, l: corr[(s, l)].mean()
    bt = lambda s, l: boot[(s, l)]
    rep = {"note": "exploratory, post hoc; not a verdict", "chance": CHANCE, "questions": n, "share_lost": {}, "uk_minus_en": {}}
    for scheme in ("S3_s4r32", "S3V4_s4r32"):
        for lang in LANGS:
            if (scheme, lang) not in corr:
                continue
            b = share(bt, scheme, lang)
            rep["share_lost"][f"{scheme} {lang}"] = dict(
                value=float(share(point, scheme, lang)), ci=[float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))])
        if (scheme, "uk") not in corr or (scheme, "en") not in corr:
            continue
        diff = share(bt, scheme, "uk") - share(bt, scheme, "en")
        rep["uk_minus_en"][scheme] = dict(
            value=float(share(point, scheme, "uk") - share(point, scheme, "en")),
            ci=[float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))])
    if skipped:
        rep["skipped_no_scores"] = skipped
        print("skipped (no scores):", ", ".join(skipped))
    (d / "exploratory_headroom.json").write_text(json.dumps(rep, indent=1) + "\n")
    for k, v in rep["share_lost"].items():
        print(f"{k:16s} {100 * v['value']:5.1f}%  [{100 * v['ci'][0]:.1f}, {100 * v['ci'][1]:.1f}]")
    for k, v in rep["uk_minus_en"].items():
        print(f"UK - EN {k:11s} {100 * v['value']:+5.1f} pp  [{100 * v['ci'][0]:+.1f}, {100 * v['ci'][1]:+.1f}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
