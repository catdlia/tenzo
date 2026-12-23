#!/usr/bin/env python3
"""Plan for the cache types of llama.cpp at 5.5 bits per element, chosen and tested in the simulator (results/2026-12-22_fix/PLAN.md section 6, criterion L6).

    python scripts/kv_alloc_engine.py --model eurollm-1.7b --out OUT [--model-dir DIR]

OUT/<model>/engine_sens_*, engine_plans.json (E = chosen on English, NTREX 0-15), engine_test_*: the same windows notebooks/kaggle_fix_engine.py scores in the engine.
"""
import argparse
import json
import pathlib
import subprocess
import sys

import kv_alloc_plans as P

LANGS = "eng,ukr,pol"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--model-dir")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--rows", type=int, default=16)
    ap.add_argument("--sens-langs", default=LANGS, help="languages with a plan of their own; L6 needs only eng")
    ap.add_argument("--test-langs", default=LANGS)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d = pathlib.Path(a.out) / a.model

    def measure(*args):
        cmd = [sys.executable, str(pathlib.Path(__file__).with_name("kv_alloc_measure.py")), *args, "--model", a.model, "--out", a.out, "--device", a.device, "--rows", str(a.rows), "--threads", str(a.threads)]
        subprocess.run(cmd + (["--model-dir", a.model_dir] if a.model_dir else []), check=True)

    measure("sens", "--tag", "engine_sens", "--levels", ",".join(P.ENGINE), "--langs", a.sens_langs)
    plans = P.build_engine({x: d / f"engine_sens_ntrex_{x}.csv" for x in a.sens_langs.split(",")})
    (d / "engine_plans.json").write_text(json.dumps({"*": plans}) + "\n")
    for corpus, windows in (("ntrex", "16:32"), ("flores", "0:32")):
        measure("plans", "--plans", str(d / "engine_plans.json"), "--tag", "engine_test", "--corpus", corpus, "--windows", windows, "--langs", a.test_langs)


if __name__ == "__main__":
    main()
