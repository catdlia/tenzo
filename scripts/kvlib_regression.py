#!/usr/bin/env python3
"""End-to-end regression of `tenzo.kv` against the committed FLORES-32 score files (checks R3, R4, R5 of
results/2026-12-18_kvlib/PLAN.md). Run one --check per process: each loads one model.

    python scripts/kvlib_regression.py --check bitnet  --out results/2026-12-18_kvlib/regression/bitnet
    python scripts/kvlib_regression.py --check eurollm --out results/2026-12-18_kvlib/regression/eurollm_venv
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from tenzo.kv.data import read_ids  # noqa: E402
from tenzo.kv.scoring import scheme_file_stem, score_windows  # noqa: E402

H3 = ROOT / "results" / "2026-11-24_agent2" / "H3"
EUROLLM = pathlib.Path("~/tenzo-refs/hf/eurollm-1.7b").expanduser()
N = 4


def windows_of(path: pathlib.Path):
    """header, {wid: (n_tokens, nll, w line, lp line)}"""
    lines = path.read_text(encoding="utf-8").splitlines()
    out = {}
    for i, ln in enumerate(lines):
        if ln.startswith("w "):
            _, wid, n, nll = ln.split()
            out[int(wid)] = (int(n), float(nll), ln, lines[i + 1])
    return lines[0], out


def compare(got_path: pathlib.Path, ref_path: pathlib.Path) -> dict:
    gh, got = windows_of(got_path)
    rh, ref = windows_of(ref_path)
    assert sorted(got) == list(range(N)), sorted(got)
    identical = gh == rh and all(got[w][2:] == ref[w][2:] for w in range(N))
    counts = all(got[w][0] == ref[w][0] for w in range(N))
    max_dnll = max(abs(got[w][1] - ref[w][1]) for w in range(N))
    ratio = sum(got[w][1] for w in range(N)) / sum(ref[w][1] for w in range(N))
    ok = counts and (identical or (max_dnll <= 1e-4 and 0.99999 <= ratio <= 1.00001))
    return dict(byte_identical=identical, counts_equal=counts, max_abs_dnll=max_dnll, pooled_ratio=ratio, ok=ok)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", required=True, choices=["bitnet", "eurollm"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = ROOT / a.out
    ids = {L: H3 / f"flores_{a.check}_{L}.ids" for L in ("en", "uk")}
    t0 = time.time()
    report: dict = {"check": a.check}

    if a.check == "bitnet":
        from tenzo.kv import BitNetRunner

        runner = BitNetRunner(threads=4)
        schemes, chunk, ref_dir = ["S3+s4r32"], 4, H3 / "scores" / "bitnet"
    else:
        from tenzo.kv import HFRunner

        runner = HFRunner(EUROLLM, device="cpu", dtype="legacy", threads=6, local_files_only=True)
        schemes, chunk, ref_dir = ["fp", "tenzo_int8", "S3+s4r32"], 4, H3 / "scores" / "eurollm"
        pair = [read_ids(ids["en"])[0], read_ids(ids["uk"])[0]]
        report["R5_parity_max_abs_dlp"] = runner.check_parity(pair, ("fp", "S3+s4r32"), tol=1e-5)
        print("R5 parity", report["R5_parity_max_abs_dlp"], flush=True)

    report["info"] = runner.info()
    report["info"]["model"] = report["info"]["model"].replace(str(pathlib.Path.home()), "~")
    score_windows(runner, ids, schemes, out, model_name=a.check, chunk=chunk, max_windows=N, fresh=True)
    report["files"] = {}
    for sch in schemes:
        for L in ("en", "uk"):
            name = f"{scheme_file_stem(sch)}_{L}.txt"
            report["files"][name] = res = compare(out / name, ref_dir / name)
            print(f"{a.check} {name}: identical={res['byte_identical']} max|dNLL|={res['max_abs_dnll']:.3e} "
                  f"ratio={res['pooled_ratio']:.8f} {'PASS' if res['ok'] else 'FAIL'}", flush=True)
    report["ok"] = all(r["ok"] for r in report["files"].values())
    report["elapsed_s"] = round(time.time() - t0, 1)
    (out / "report.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print("RESULT:", "PASS" if report["ok"] else "FAIL", flush=True)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
