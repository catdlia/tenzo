#!/usr/bin/env python3
"""Blind gate verifier for D-A9 (llama.cpp real weight formats, six other families).

Usage:
  python3 verify_da9_gates.py --dir <MODEL>.cuda [--smoke]
  python3 verify_da9_gates.py selftest   (or --selftest)

Checks ONLY meta.json plus file presence/header/row count of ntrexgguf_<lang>.csv:
gates.pass == True, cublas_compute == "f32", expected CSV files exist/non-empty with the right header and
row count (KL columns are NOT read or printed), groups, pinned llama.cpp commit, gpus (Tesla T4 schedule),
expected 8 languages (or only eng with --smoke). Prints PASS/FAIL per gate + reasons on failure; exit 0/1.
Never prints any KL number.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import pathlib
import sys
import tempfile

COMMIT = "7b923e60af99239b876f33c192b736623ab573cf"
LANGS8 = ("eng", "ukr", "deu", "pol", "ces", "bul", "tur", "ell")
FORMATS = ("Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M", "Q3_K_M", "Q2_K")
HEADER = "scheme,window,n,kl_sum,nfp,nq,top1"
# From notebooks/kaggle_jobs/bits_da9_*.json (Tesla T4 jobs).
EXPECTED = {
    "eurollm-1.7b": dict(groups=3, gpus="0"),
    "gemma-3-4b-pt": dict(groups=6, gpus="0,1"),
    "llama-3.2-3b": dict(groups=6, gpus="0"),
    "olmo-2-1b": dict(groups=3, gpus="0"),
    "qwen3-1.7b": dict(groups=3, gpus="0"),
    "smollm3-3b": dict(groups=6, gpus="0"),
}
GATES = ("meta", "gates.pass", "cublas_compute", "groups", "llama_commit", "gpus", "langs", "files", "csv_shape")


def verify_gates(d: pathlib.Path, smoke: bool = False, out=None) -> int:
    out = out if out is not None else sys.stdout
    d = pathlib.Path(d)
    reasons: dict[str, list[str]] = {g: [] for g in GATES}

    meta = None
    mpath = d / "meta.json"
    if not mpath.exists():
        reasons["meta"].append("missing meta.json")
    else:
        try:
            meta = json.loads(mpath.read_text(encoding="utf-8"))
        except Exception as e:
            reasons["meta"].append(f"cannot read meta.json ({e})")
    if meta is None:
        for g in GATES:
            if not reasons[g]:
                reasons[g].append("meta unavailable")
        _print(out, reasons)
        return 1

    # meta contract / model name / device
    stem = d.name[:-5] if d.name.endswith(".cuda") else d.name
    model = meta.get("model")
    if not d.name.endswith(".cuda"):
        reasons["meta"].append("directory name does not end with .cuda")
    if model not in EXPECTED:
        reasons["meta"].append("model is not one of the six D-A9 models")
    elif model != stem:
        reasons["meta"].append("meta.model differs from directory name")
    if meta.get("device") != "cuda":
        reasons["meta"].append("device is not cuda")
    exp = EXPECTED.get(model, {})

    if not (isinstance(meta.get("gates"), dict) and meta["gates"].get("pass") is True):
        reasons["gates.pass"].append("gates.pass is not true")
    if meta.get("cublas_compute") != "f32":
        reasons["cublas_compute"].append("cublas_compute is not f32")
    if exp and meta.get("groups") != exp["groups"]:
        reasons["groups"].append("groups differ from the D-A9 job configuration")
    if not isinstance(meta.get("groups"), int) or meta.get("groups", 0) < 1:
        if not reasons["groups"]:
            reasons["groups"].append("groups missing or not positive")
    if meta.get("llama_commit") != COMMIT:
        reasons["llama_commit"].append("llama.cpp commit is not the pinned one")

    gpus = meta.get("gpus")
    if gpus is None or gpus == "":
        reasons["gpus"].append("gpus is missing (not a CUDA Tesla T4 run)")
    elif exp and str(gpus) != exp["gpus"]:
        reasons["gpus"].append("gpus differs from the D-A9 Tesla T4 job configuration")
    if "gpu_names" in meta:
        gn = meta.get("gpu_names") or []
        if not isinstance(gn, list) or not gn or not all(isinstance(x, str) and "t4" in x.lower().replace(" ", "") for x in gn):
            reasons["gpus"].append("gpu_names is not Tesla T4")
    elif meta.get("gpu_name") is not None:
        if "t4" not in str(meta.get("gpu_name")).lower().replace(" ", ""):
            reasons["gpus"].append("gpu_name is not Tesla T4")

    expected_langs = ("eng",) if smoke else LANGS8
    nwin = 2 if smoke else 32
    expected_rows = len(FORMATS) * nwin + min(2, nwin)  # formats + self rows (default --self-windows 2)
    for lang in expected_langs:
        fp = d / f"ntrexgguf_{lang}.csv"
        if not fp.exists():
            reasons["langs"].append(f"missing language file {lang}")
            reasons["files"].append(f"missing ntrexgguf_{lang}.csv")
            continue
        if fp.stat().st_size <= 0:
            reasons["files"].append(f"empty ntrexgguf_{lang}.csv")
        try:
            with open(fp, encoding="utf-8", errors="replace") as f:
                header = f.readline().rstrip("\r\n")
                # count rows only; never split/parse or print KL columns
                nlines = sum(1 for _ in f)
        except Exception as e:
            reasons["csv_shape"].append(f"{lang}: cannot read file ({e})")
            continue
        if header != HEADER:
            reasons["csv_shape"].append(f"{lang}: unexpected header")
        if nlines != expected_rows:
            reasons["csv_shape"].append(f"{lang}: unexpected row count (expected {expected_rows})")
    _print(out, reasons)
    return 1 if any(reasons[g] for g in GATES) else 0


def _print(out, reasons: dict) -> None:
    failed = False
    for g in GATES:
        st = "FAIL" if reasons[g] else "PASS"
        if st == "FAIL":
            failed = True
        print(f"{st} {g}", file=out)
    if failed:
        print("REASONS:", file=out)
        for g in GATES:
            for r in reasons[g]:
                print(f"- {g}: {r}", file=out)
    print(f"RESULT: {'FAIL' if failed else 'PASS'}", file=out)


def _write_dir(td: pathlib.Path, model="olmo-2-1b", *, gates_pass=True, cublas="f32", groups=None,
               commit=COMMIT, gpus=None, langs=LANGS8, nwin=32, header=HEADER, empty_lang=None,
               rows_override=None, device="cuda", meta_model=None):
    exp = EXPECTED[model]
    d = td / f"{model}.cuda"
    d.mkdir(parents=True, exist_ok=True)
    meta = dict(model=meta_model if meta_model is not None else model, device=device, llama_commit=commit,
                chunk=256, skip=0, groups=exp["groups"] if groups is None else groups,
                cublas_compute=cublas, gpus=exp["gpus"] if gpus is None else gpus,
                gates={"pass": bool(gates_pass), "finite": True}, formats={}, seconds={})
    (d / "meta.json").write_text(json.dumps(meta))
    nrows = len(FORMATS) * nwin + min(2, nwin) if rows_override is None else rows_override
    for lang in langs:
        p = d / f"ntrexgguf_{lang}.csv"
        if lang == empty_lang:
            p.write_bytes(b"")
            continue
        with open(p, "w", encoding="utf-8") as f:
            f.write(header + "\n")
            for i in range(nrows):
                # distinctive KL-like number; verifier must never print it
                f.write(f"Q4_K_M,{i},200,123456.789012,111111.222222,333333.444444,7\n")
    return d


def selftest() -> int:
    checks = []

    def rec(name, cond, info=""):
        checks.append((name, bool(cond), info))
        print(f"selftest {name}: {'ok' if cond else 'FAIL'} {info}", flush=True)

    def run(d, smoke=False):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = verify_gates(d, smoke=smoke, out=buf)
        return rc, buf.getvalue()

    with tempfile.TemporaryDirectory(prefix="da9_gates_") as td0:
        td = pathlib.Path(td0)
        d = _write_dir(td / "base")
        rc, out = run(d)
        rec("synthetic_pass", rc == 0 and "RESULT: PASS" in out and all(f"PASS {g}" in out for g in GATES))
        rec("no_kl_numbers_printed", "123456" not in out and "333333" not in out and "kl_sum" not in out.lower())

        d = _write_dir(td / "gp", gates_pass=False)
        rc, out = run(d)
        rec("gates_pass_caught", rc == 1 and "FAIL gates.pass" in out)

        d = _write_dir(td / "cb", cublas="auto")
        rc, out = run(d)
        rec("cublas_caught", rc == 1 and "FAIL cublas_compute" in out)

        d = _write_dir(td / "lang", langs=LANGS8[:-1])
        rc, out = run(d)
        rec("missing_lang_caught", rc == 1 and "FAIL langs" in out and "FAIL files" in out)

        d = _write_dir(td / "empty", empty_lang="ukr")
        rc, out = run(d)
        rec("empty_csv_caught", rc == 1 and "FAIL files" in out and "FAIL csv_shape" in out)

        d = _write_dir(td / "header", header="scheme,window,n,kl_sum,nfp,nq")
        rc, out = run(d)
        rec("bad_header_caught", rc == 1 and "FAIL csv_shape" in out)

        d = _write_dir(td / "rows", rows_override=50)
        rc, out = run(d)
        rec("wrong_row_count_caught", rc == 1 and "FAIL csv_shape" in out)

        d = _write_dir(td / "groups", groups=6)
        rc, out = run(d)
        rec("groups_caught", rc == 1 and "FAIL groups" in out)

        d = _write_dir(td / "commit", commit="deadbeef")
        rc, out = run(d)
        rec("llama_commit_caught", rc == 1 and "FAIL llama_commit" in out)

        d = _write_dir(td / "gpus", gpus="")
        rc, out = run(d)
        rec("gpus_missing_caught", rc == 1 and "FAIL gpus" in out)

        d = _write_dir(td / "gpu_t4", gpus="0,1")
        rc, out = run(d)
        rec("gpus_wrong_cards_caught", rc == 1 and "FAIL gpus" in out)

        d = _write_dir(td / "cpu", device="cpu")
        rc, out = run(d)
        rec("device_cpu_caught", rc == 1 and "FAIL meta" in out)

        d = _write_dir(td / "model", meta_model="smollm3-3b")
        rc, out = run(d)
        rec("model_name_mismatch_caught", rc == 1 and "FAIL meta" in out)

        # smoke: only eng, 2 windows, works with or without --smoke? --smoke passes; without it fails missing langs
        d = _write_dir(td / "smoke", langs=("eng",), nwin=2)
        rc, out = run(d, smoke=True)
        rec("smoke_pass", rc == 0 and "RESULT: PASS" in out)
        rc, out = run(d, smoke=False)
        rec("smoke_without_flag_fails", rc == 1 and "FAIL langs" in out)

        # gemma two-card expected gpus "0,1"
        d = _write_dir(td / "gemma", model="gemma-3-4b-pt")
        rc, out = run(d)
        rec("gemma_two_card_default_pass", rc == 0 and "RESULT: PASS" in out)

    ok = all(c[1] for c in checks)
    print(f"selftest RESULT: {'PASS' if ok else 'FAIL'} ({sum(c[1] for c in checks)}/{len(checks)} checks)")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("selftest_word", nargs="?")
    a = ap.parse_args()
    if a.selftest or a.selftest_word == "selftest":
        return selftest()
    if not a.dir:
        ap.error("--dir is required unless selftest is given")
    return verify_gates(pathlib.Path(a.dir), smoke=a.smoke)


if __name__ == "__main__":
    sys.exit(main())
