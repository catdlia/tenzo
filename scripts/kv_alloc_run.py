#!/usr/bin/env python3
"""Everything results/2026-12-22_fix/PLAN.md needs from one model, in the order that fails cheaply; restartable, finished files are skipped.

    python scripts/kv_alloc_run.py --model qwen3-1.7b --out OUT [--model-dir DIR] [--on-g2-fail stop|fallback]

gate G0/G1 -> sensitivities eng, ukr -> gate G2 -> the other languages -> plans -> uni on calibration windows -> held-out NTREX and FLORES.
OUT/<model>/status.json says where it stopped. Exit: 0 done, 1 error or failed G0/G1, 3 out of time (KV_DEADLINE), 4 stopped at G2.
"""
import argparse
import json
import os
import pathlib
import subprocess
import sys
import time

import kv_alloc_plans as P

HERE = pathlib.Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--model-dir")
    ap.add_argument("--rows", type=int, default=16)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--on-g2-fail", choices=("stop", "fallback"), default="stop")
    ap.add_argument("--helper", action="store_true", help="second card: the same files from the last language backwards, status.json is left to the main process")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d = pathlib.Path(a.out) / a.model
    d.mkdir(parents=True, exist_ok=True)
    status = json.loads((d / "status.json").read_text()) if (d / "status.json").exists() else {}

    def note(**kw):
        if a.helper:
            return
        status.update(kw)
        (d / "status.json").write_text(json.dumps(status, indent=1, default=float) + "\n")

    def measure(step, mode, *args):
        t = time.time()
        rc = subprocess.run([sys.executable, str(HERE / "kv_alloc_measure.py"), mode, "--model", a.model, "--out", a.out, "--device", a.device, "--rows", str(a.rows),
                             *(["--model-dir", a.model_dir] if a.model_dir else []), *args]).returncode
        note(**{step: dict(exit=rc, seconds=round(time.time() - t))})
        if rc:
            note(stopped=step)
            sys.exit(3 if rc == 3 else 1)

    if a.helper:
        back = ",".join(reversed(P.LANGS))
        measure("sens", "sens", "--langs", back)
        while not (d / "plans.json").exists():
            state = json.loads((d / "status.json").read_text()) if (d / "status.json").exists() else {}
            if "stopped" in state or time.time() > float(os.environ.get("KV_DEADLINE", "inf")):
                sys.exit(3)
            time.sleep(10)
        f = str(d / "plans.json")
        measure("test", "plans", "--plans", f, "--tag", "test", "--corpus", "flores", "--windows", "0:32", "--langs", back)
        measure("test", "plans", "--plans", f, "--tag", "test", "--windows", "16:32", "--langs", back)
        return
    status.pop("stopped", None)
    if not (d / f"gate_{a.device}.json").exists() or status.get("gate", {}).get("exit"):
        measure("gate", "gate", "--langs", "eng,ukr")
    measure("sens_first", "sens", "--langs", "eng,ukr")
    n = P.load(d / "sens_ntrex_eng.csv")[0].shape[1]
    (d / "g2.json").write_text(json.dumps({"*": {f"r{j}@{b}": P.as_plan(p) for b in (*P.BUDGETS, P.REMEDY) for j, p in enumerate(P.random_plans(n, b))}}) + "\n")
    measure("g2_run", "plans", "--plans", str(d / "g2.json"), "--tag", "g2", "--windows", "0:4", "--langs", "eng,ukr")
    g2 = P.check_g2(d, budgets=(*P.BUDGETS, P.REMEDY))          # at REMEDY it is printed only
    note(G2=g2)
    print("G2", json.dumps(g2, default=float), flush=True)
    failed = [b for b in P.BUDGETS if not g2[f"pass@{b}"]]
    if failed and a.on_g2_fail == "stop":
        note(stopped=f"G2 at budgets {failed}")
        sys.exit(4)
    measure("sens_rest", "sens")
    sens, eq = ({x: P.load(d / f"sens_ntrex_{x}.csv", e) for x in P.LANGS} for e in (False, True))
    plans = P.build(sens, eq)
    for b in failed:                                   # plan section 4: measure again from the uniform base of this budget
        level = 2 ** (b - 1)
        tag, every = f"sens-base{level}", ",".join(map(str, P.alloc.LEVELS))
        measure(f"{tag}_first", "sens", "--base", str(level), "--levels", every, "--langs", "eng,ukr")
        note(**{f"G2_base{level}": P.check_g2(d, tag, budgets=(b,))})
        measure(tag, "sens", "--base", str(level), "--levels", every)
        sens, eq = ({x: P.load(d / f"{tag}_ntrex_{x}.csv", e, level) for x in P.LANGS} for e in (False, True))
        for x, group in P.build(sens, eq, (b,)).items():
            plans[x].update(group)
    (d / "plans.tmp").write_text(json.dumps(plans) + "\n")
    (d / "plans.tmp").rename(d / "plans.json")
    f = str(d / "plans.json")
    measure("cal", "plans", "--plans", f, "--tag", "cal", "--windows", "0:16", "--scheme-filter", "uni@3,uni@4")
    measure("test_ntrex", "plans", "--plans", f, "--tag", "test", "--windows", "16:32")
    measure("test_flores", "plans", "--plans", f, "--tag", "test", "--corpus", "flores", "--windows", "0:32")
    note(done=True)


if __name__ == "__main__":
    main()
