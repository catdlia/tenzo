#!/usr/bin/env python3
"""A2 of results/2026-12-19_realkv/PLAN.md: V2 of the four Kaggle models against the HF `legacy` CPU base scores
(validation/hf_ref/<model>/fp_<lang>.txt, windows 0-3). Runs realkv_v2_compare.py per (model, corpus) with the planned rule
(pooled NLL ratio llama.cpp CUDA f16/f16 over HF fp in [0.99, 1.01]) and prints one line per model.

    python3 scripts/realkv_v2_hfref.py            # compare, write validation/v2/v2_<run>.json, print the status
    python3 scripts/realkv_v2_hfref.py --apply    # additionally flip validation/v2_status.json (passed / failed)
A model passes when every comparison of it (EN/UK on flores32, BG on flores11 for the Gemma family) is inside the interval.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys

RUN = pathlib.Path(__file__).resolve().parent.parent / "results" / "2026-12-19_realkv"
MODELS = {
    "gemma-2-9b-it": [("flores32", "en,uk"), ("flores11", "bg")],
    "mamaylm-gemma-2-9b-it-v0.1": [("flores32", "en,uk"), ("flores11", "bg")],
    "bggpt-gemma-2-9b-it-v1.0": [("flores32", "en,uk"), ("flores11", "bg")],
    "qwen2.5-7b": [("flores32", "en,uk")],
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    status_p = RUN / "validation" / "v2_status.json"
    status = json.loads(status_p.read_text(encoding="utf-8"))
    rc = 0
    for m, parts in MODELS.items():
        run = f"{m}.cuda.q8_0"
        ok, pooled = True, {}
        for corpus, langs in parts:
            out = RUN / "validation" / "v2" / f"v2_{run}.{corpus}.json"
            ref = RUN / "validation" / "hf_ref" / m / "fp"
            if not all((RUN / "validation" / "hf_ref" / m / f"fp_{l}.txt").exists() for l in langs.split(",")):
                print(f"{m}: no hf_ref files for {langs} yet", file=sys.stderr)
                ok = None
                break
            cmd = [sys.executable, str(pathlib.Path(__file__).with_name("realkv_v2_compare.py")),
                   "--a", str(RUN / "scores" / corpus / run / "f16_f16"), "--b", str(ref), "--langs", langs,
                   "--windows", "0-3", "--lo", "0.99", "--hi", "1.01", "--label", f"{run} {corpus}", "--out", str(out)]
            subprocess.run(cmd, check=False, stdout=subprocess.DEVNULL)  # exit 1 = outside the interval; the JSON is written either way
            d = json.loads(out.read_text(encoding="utf-8"))
            ok = ok and bool(d["passed"])
            pooled.update({f"{corpus}/{l}": round(x["pooled_ratio"], 5) for l, x in d["langs"].items()})
        if ok is None:
            rc = 1
            continue
        print(f"{run}: {'PASS' if ok else 'FAIL'} {pooled}")
        if a.apply:
            status[run]["status"] = "passed" if ok else "failed"
            status[run]["evidence"] = [f"validation/v2/v2_{run}.{c}.json" for c, _ in parts]
    if a.apply:
        status_p.write_text(json.dumps(status, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
