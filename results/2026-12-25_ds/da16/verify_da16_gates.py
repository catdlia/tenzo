#!/usr/bin/env python3
"""Blind gate verifier for D-A16 (controlled adaptation of UK/BG from a base, first or second base).

Usage:
  python3 verify_da16_gates.py --base-dir DIR --runs UK-1=DIR,UK-2=DIR,BG-1=DIR[,BG-2=DIR]
                               [--base llama-3.2-1b|qwen3-1.7b] [--probe-train-meta PATH]
  python3 verify_da16_gates.py selftest   (or --selftest)

Checks gates only (from scripts/bits_da16.py analyze_main and PLAN section 26):
  runs        : four runs UK-1/UK-2/BG-1/BG-2, or the BG-2-cut trio UK-1/UK-2/BG-1
  eager       : eager_max_abs_dlp present and < 1e-3 in every measurement meta (base included)
  tokens      : identical fp token counts (n) across base and all runs for NTREX 8 langs, WMT24++ 4 langs
  kl_falling  : (hidden check) KL sums fall strictly with u8..u64; no KL value is printed
  nll_gate    : on WMT24++ the taught language NLL is at least 2% below base in each run (no ratio printed)
  loss_finite : loss_finite is true in every train_meta.json
  dedup       : dedup_log.json exists at train_meta.data_dir and final_overlap_zero is true
  gpus        : identical measurement GPU/versions (info.gpus, gpu_name, torch, transformers), identical
                non-empty training GPU names across runs (and probe if given), distinct docs_digest
  base        : pinned base name/repo/revision matches --base (inferred if omitted) in every train_meta
  docs        : n_docs positive int; docs_overlap_with_llama_pct present/0..100 (required for second base),
                and both agree with the prepared data meta.json / slice when available

Prints PASS/FAIL per gate, REASONS on failure, exit 0/1. Never computes or prints KL / did / delta numbers and
never reads any real D-A16 data unless pointed at it by the caller; selftest uses synthetic temp dirs only.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import io
import json
import math
import pathlib
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[3]
BASES = {
    "llama-3.2-1b": dict(repo="unsloth/Llama-3.2-1B", revision="9535bd9b1d1dea6acafbdc4813b728796aeb28da"),
    "qwen3-1.7b": dict(repo="Qwen/Qwen3-1.7B-Base", revision="ea980cb0a6c2ae4b936e82123acc929f1cec04c1"),
}
LANGS8 = ("eng", "ukr", "deu", "pol", "ces", "bul", "tur", "ell")
WMT = ("eng", "ukr", "bul", "pol")
CORPORA = {"ntrex": LANGS8, "wmt24pp": WMT}
LEVELS = (8, 11, 16, 23, 32, 64)
RUN_SETS = (
    {"UK-1", "UK-2", "BG-1", "BG-2"},
    {"UK-1", "UK-2", "BG-1"},  # BG-2 cut
)
GATES = ("runs", "eager", "tokens", "kl_falling", "nll_gate", "loss_finite", "dedup", "gpus", "base", "docs")


def load_windows(path: pathlib.Path) -> dict:
    """Return {corpus: {lang: {scheme: {window: (n, kl, lp)}}}}; values are never printed."""
    rows: dict = {}
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r.get("variant") and r["variant"] != "a":
                continue
            c, lang, sch = r["corpus"], r["lang"], r["scheme"]
            w = int(r["window"])
            kl = float(r["kl"]) if "kl" in r and r.get("kl", "") != "" else float(r["kl_sum"])
            lp = float(r["lp_fp_sum"]) if r.get("lp_fp_sum", "") != "" else 0.0
            rows.setdefault(c, {}).setdefault(lang, {}).setdefault(sch, {})[w] = (int(r["n"]), kl, lp)
    return rows


def _find_train_meta(run_dir: pathlib.Path, measure_meta: dict) -> tuple[pathlib.Path | None, dict | None]:
    cands = [run_dir / "train_meta.json"]
    md = measure_meta.get("model_dir")
    if md:
        cands += [pathlib.Path(md).parent / "train_meta.json", pathlib.Path(md) / "train_meta.json"]
    for p in cands:
        if p.exists():
            try:
                return p, json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                return p, None
    return None, None


def verify_gates(base_dir: str, runs: dict[str, str], base: str | None = None,
                 probe_train_meta: str | None = None, out=None) -> int:
    out = out if out is not None else sys.stdout
    reasons: dict[str, list[str]] = {g: [] for g in GATES}

    # ---- run set / BG-2-cut compatibility
    names = set(runs)
    if names not in RUN_SETS:
        reasons["runs"].append("expected four runs UK-1,UK-2,BG-1,BG-2 or the BG-2-cut trio UK-1,UK-2,BG-1")
        for g in GATES[1:]:
            reasons[g].append("not evaluated: run set is invalid")
        _print(out, reasons)
        return 1
    three_runs = (names == {"UK-1", "UK-2", "BG-1"})
    dirs = {"base": pathlib.Path(base_dir)}
    dirs.update({n: pathlib.Path(d) for n, d in runs.items()})

    # ---- meta loading
    metas: dict[str, dict] = {}
    train_paths: dict[str, pathlib.Path | None] = {}
    tmetas: dict[str, dict] = {}
    for name, d in dirs.items():
        try:
            metas[name] = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        except Exception as e:
            reasons["eager"].append(f"{name}: cannot read meta.json")
            reasons["gpus"].append(f"{name}: meta unavailable")
            if name != "base":
                reasons["loss_finite"].append(f"{name}: meta unavailable")
                reasons["dedup"].append(f"{name}: meta unavailable")
                reasons["base"].append(f"{name}: meta unavailable")
                reasons["docs"].append(f"{name}: meta unavailable")
            continue
        if name != "base":
            tp, tm = _find_train_meta(d, metas[name])
            train_paths[name] = tp
            if tm is None:
                reasons["loss_finite"].append(f"{name}: train_meta missing or unreadable")
                reasons["dedup"].append(f"{name}: train_meta missing or unreadable")
                reasons["base"].append(f"{name}: train_meta missing or unreadable")
                reasons["docs"].append(f"{name}: train_meta missing or unreadable")
            else:
                tmetas[name] = tm

    # ---- eager < 1e-3 (base and every run)
    for name in dirs:
        m = metas.get(name)
        if m is None:
            continue
        if "eager_max_abs_dlp" not in m:
            reasons["eager"].append(f"{name}: eager gate missing")
            continue
        try:
            ev = float(m["eager_max_abs_dlp"])
        except Exception:
            reasons["eager"].append(f"{name}: eager gate is not numeric")
            continue
        if not math.isfinite(ev) or ev < 0 or ev >= 1e-3:
            reasons["eager"].append(f"{name}: eager gate failed")

    # ---- load windows.csv for tokens / KL monotonic / NLL gate
    loaded: dict[str, dict] = {}
    for name, d in dirs.items():
        try:
            loaded[name] = load_windows(d / "windows.csv")
        except Exception as e:
            reasons["tokens"].append(f"{name}: cannot read windows.csv")
            reasons["kl_falling"].append(f"{name}: cannot read windows.csv")
            reasons["nll_gate"].append(f"{name}: cannot read windows.csv")

    def corpus_lang_shape(corpus: str, lang: str) -> tuple[list, list, dict]:
        missing_schemes = []
        wsets = {}
        for sch in ("fp", *(f"u{L}" for L in LEVELS)):
            ws = []
            for name in dirs:
                w = loaded.get(name, {}).get(corpus, {}).get(lang, {}).get(sch)
                if not w:
                    missing_schemes.append((name, sch))
                    continue
                ws.append(tuple(sorted(w)))
            wsets[sch] = ws
        return missing_schemes, [list(x) for x in wsets.get("fp", [])], wsets

    base_n = {}
    for corpus, langs in CORPORA.items():
        for lang in langs:
            missing, all_ws, wsets = corpus_lang_shape(corpus, lang)
            if missing:
                reasons["tokens"].append(f"{corpus}/{lang}: missing data ({len(missing)} model/scheme pairs)")
                reasons["kl_falling"].append(f"{corpus}/{lang}: missing data")
                if corpus == "wmt24pp":
                    reasons["nll_gate"].append(f"{corpus}/{lang}: missing data")
                continue
            bfp = loaded["base"][corpus][lang]["fp"]
            bw = sorted(bfp)
            # window alignment and fp token counts across base and runs
            ref_n = [bfp[w][0] for w in bw]
            base_n[corpus, lang] = ref_n
            if len(bw) != 32:
                reasons["tokens"].append(f"base {corpus}/{lang}: unexpected window count")
            for name in dirs:
                ww = loaded.get(name, {}).get(corpus, {}).get(lang, {}).get("fp")
                if not ww:
                    reasons["tokens"].append(f"{name} {corpus}/{lang}: fp missing")
                    continue
                ws = sorted(ww)
                if ws != bw:
                    reasons["tokens"].append(f"{name} {corpus}/{lang}: window indices differ")
                    continue
                if [ww[w][0] for w in ws] != ref_n:
                    reasons["tokens"].append(f"tokens differ {name} {corpus}/{lang}")
            # KL strictly falls with L (finite) for every model, never printing values
            for name in dirs:
                ww = loaded.get(name, {}).get(corpus, {}).get(lang, {})
                sums = []
                ok = True
                for L in LEVELS:
                    sch = ww.get(f"u{L}")
                    if not sch:
                        reasons["kl_falling"].append(f"{name} {corpus}/{lang}: u{L} missing")
                        ok = False
                        break
                    if len(sch) != 32:
                        reasons["kl_falling"].append(f"{name} {corpus}/{lang}: u{L} unexpected window count")
                        ok = False
                        break
                    ks = sum(v[1] for v in sch.values())
                    if not math.isfinite(ks):
                        reasons["kl_falling"].append(f"{name} {corpus}/{lang}: non-finite KL sum")
                        ok = False
                        break
                    sums.append(ks)
                if ok and not all(sums[i + 1] < sums[i] for i in range(len(sums) - 1)):
                    reasons["kl_falling"].append(f"{name} {corpus}/{lang}: KL not falling with L")

    # ---- NLL gate on WMT24++ (taught language at least 2% lower than base; no ratio printed)
    wb = loaded.get("base", {}).get("wmt24pp", {})
    for name in runs:
        w = loaded.get(name, {}).get("wmt24pp", {})
        taught = "ukr" if name.startswith("UK") else "bul"
        if taught not in wb or "fp" not in wb.get(taught, {}) or taught not in w or "fp" not in w.get(taught, {}):
            reasons["nll_gate"].append(f"{name}: missing WMT24++ fp data for taught language")
            continue
        try:
            def nll(lang_rows):
                fp = lang_rows["fp"]
                n = sum(v[0] for v in fp.values())
                lp = sum(v[2] for v in fp.values())
                if n <= 0:
                    raise ValueError("non-positive token count")
                return -lp / n
            rb = nll(wb[taught])
            rr = nll(w[taught])
            if not (math.isfinite(rb) and math.isfinite(rr)) or rb <= 0:
                reasons["nll_gate"].append(f"{name}: non-finite NLL")
            elif rr > rb * 0.98:
                reasons["nll_gate"].append(f"{name}: NLL gate failed for taught language")
        except Exception:
            reasons["nll_gate"].append(f"{name}: cannot evaluate NLL gate")

    # ---- training meta gates: loss_finite, dedup, training GPU, digests, base, docs
    expected_base = base
    if expected_base is None:
        inferred = {tm.get("base", {}).get("name") if isinstance(tm.get("base"), dict) else None
                    for tm in tmetas.values()}
        if len(inferred) == 1 and next(iter(inferred)) in BASES:
            expected_base = next(iter(inferred))
        elif inferred:
            reasons["base"].append("cannot infer a single known base name from train_meta")
    elif expected_base not in BASES:
        reasons["base"].append("unknown --base")

    for name, tm in tmetas.items():
        if not tm.get("loss_finite") is True:
            reasons["loss_finite"].append(f"{name}: loss_finite false/missing")
        dd = tm.get("data_dir")
        ded = pathlib.Path(dd) / "dedup_log.json" if dd else None
        if not ded or not ded.exists():
            reasons["dedup"].append(f"{name}: dedup_log missing")
        else:
            try:
                dl = json.loads(ded.read_text(encoding="utf-8"))
                if dl.get("final_overlap_zero") is not True:
                    reasons["dedup"].append(f"{name}: dedup final_overlap_zero is not true")
            except Exception:
                reasons["dedup"].append(f"{name}: dedup_log unreadable")

        b = tm.get("base")
        if not isinstance(b, dict):
            reasons["base"].append(f"{name}: train_meta base missing")
        elif expected_base in BASES:
            pin = BASES[expected_base]
            if b.get("name") != expected_base:
                reasons["base"].append(f"{name}: train_meta base name differs from expected")
            if b.get("repo") != pin["repo"]:
                reasons["base"].append(f"{name}: base repo differs from pinned revision")
            if b.get("revision") != pin["revision"]:
                reasons["base"].append(f"{name}: base revision differs from pinned revision")

        # docs fields: n_docs, docs_overlap_with_llama_pct for second base, consistency with data meta
        n_docs = tm.get("n_docs")
        if not isinstance(n_docs, int) or isinstance(n_docs, bool) or n_docs <= 0:
            reasons["docs"].append(f"{name}: n_docs missing or not a positive integer")
            n_docs = None
        ov = tm.get("docs_overlap_with_llama_pct")
        if ov is None:
            if expected_base == "qwen3-1.7b":
                reasons["docs"].append(f"{name}: docs_overlap_with_llama_pct missing for second base")
        else:
            try:
                ovf = float(ov)
                if not math.isfinite(ovf) or ovf < 0.0 or ovf > 100.0:
                    reasons["docs"].append(f"{name}: docs_overlap_with_llama_pct outside 0..100")
            except Exception:
                reasons["docs"].append(f"{name}: docs_overlap_with_llama_pct not numeric")
                ovf = None
        slice_name = tm.get("slice")
        if dd and slice_name and pathlib.Path(dd, "meta.json").exists():
            try:
                dm = json.loads(pathlib.Path(dd, "meta.json").read_text(encoding="utf-8"))
                db = dm.get("base", {}).get("name") if isinstance(dm.get("base"), dict) else None
                if expected_base is not None and db != expected_base:
                    reasons["base"].append(f"{name}: data meta base name differs from expected")
                sl = dm.get("slices", {}).get(slice_name)
                if not isinstance(sl, dict):
                    reasons["docs"].append(f"{name}: slice not found in prepared data meta.json")
                else:
                    if n_docs is not None and sl.get("n_docs") != n_docs:
                        reasons["docs"].append(f"{name}: n_docs differs from prepared data meta.json")
                    if ov is not None:
                        if "docs_overlap_with_llama_pct" not in sl:
                            reasons["docs"].append(f"{name}: data meta.json missing docs_overlap_with_llama_pct")
                        else:
                            try:
                                if abs(float(sl["docs_overlap_with_llama_pct"]) - float(ov)) > 1e-9:
                                    reasons["docs"].append(f"{name}: docs_overlap_with_llama_pct differs from data meta.json")
                            except Exception:
                                reasons["docs"].append(f"{name}: data meta overlap pct not numeric")
                    if expected_base == "qwen3-1.7b" and "docs_overlap_with_llama_pct" not in sl:
                        reasons["docs"].append(f"{name}: data meta.json missing docs_overlap_with_llama_pct for second base")
            except Exception:
                reasons["docs"].append(f"{name}: cannot read prepared data meta.json")
        elif dd and slice_name:
            reasons["docs"].append(f"{name}: prepared data meta.json missing")

    # ---- GPU/version gates: measurement and training
    meas_tuples = {}
    for name in dirs:
        m = metas.get(name)
        if m is None:
            continue
        info = m.get("info") if isinstance(m.get("info"), dict) else {}
        gpus = info.get("gpus")
        dev = info.get("device")
        if not gpus and not dev:
            reasons["gpus"].append(f"{name}: measurement GPU info missing")
            continue
        if not m.get("gpu_name"):
            reasons["gpus"].append(f"{name}: measurement gpu_name missing")
        if not info.get("torch") or not info.get("transformers"):
            reasons["gpus"].append(f"{name}: measurement torch/transformers version missing")
        meas_tuples[name] = (tuple(gpus or []) or (dev,), m.get("gpu_name"), info.get("torch"), info.get("transformers"))
    if len(set(meas_tuples.values())) > 1:
        reasons["gpus"].append("measurement GPU/versions differ across base and runs (or are incomplete)")

    t_gpus = {name: tm.get("gpu_name") for name, tm in tmetas.items()}
    if probe_train_meta is not None:
        try:
            ptm = json.loads(pathlib.Path(probe_train_meta).read_text(encoding="utf-8"))
            if not isinstance(ptm, dict) or not ptm.get("gpu_name"):
                reasons["gpus"].append("probe train_meta missing gpu_name")
            else:
                t_gpus["UK-0"] = ptm.get("gpu_name")
        except Exception:
            reasons["gpus"].append("probe train_meta missing or unreadable")
    if tmetas:
        if any(not v for v in t_gpus.values()):
            reasons["gpus"].append("training GPU name missing in train_meta")
        elif len(set(t_gpus.values())) > 1:
            reasons["gpus"].append("training GPU names differ across runs/probe")
        digs = [tm.get("docs_digest") for tm in tmetas.values()]
        if any(not d for d in digs) or len(set(digs)) != len(digs):
            reasons["gpus"].append("training docs_digest missing or not distinct across runs")

    _print(out, reasons, three_runs=three_runs)
    return 1 if any(reasons[g] for g in GATES) else 0


def _print(out, reasons: dict, three_runs: bool = False) -> None:
    failed = False
    for g in GATES:
        st = "FAIL" if reasons[g] else "PASS"
        if st == "FAIL":
            failed = True
        print(f"{st} {g}", file=out)
    if three_runs:
        print("NOTE runs: BG-2 cut, three runs UK-1 UK-2 BG-1 (compatible)", file=out)
    if failed:
        print("REASONS:", file=out)
        for g in GATES:
            for r in reasons[g]:
                print(f"- {g}: {r}", file=out)
    print(f"RESULT: {'FAIL' if failed else 'PASS'}", file=out)


# ---------------------------------------------------------------- synthetic selftest (CPU only)
def _write_windows(path, *, taught=(), loss_shift=0.0, token_shift=0, extra_lang=False):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("corpus,lang,scheme,window,n,kl_sum,lp_fp_sum,p2_sum\n")
        for corpus, langs in CORPORA.items():
            for lang in langs:
                for wi in range(32):
                    nn = 100 + token_shift + (wi % 3)
                    lp = (-1.95 if lang in taught else -2.0) * nn
                    f.write(f"{corpus},{lang},fp,{wi},{nn},0,{lp:.6f},{0.3*nn:.6f}\n")
                    for L in LEVELS:
                        k = math.exp(-2.0 * (math.log2(L) - 4.0) + 0.3 * LANGS8.index(lang) + loss_shift)
                        if lang in taught:
                            k *= 0.7
                        # distinctive KL-like sentinel in values; verifier must never print it
                        f.write(f"{corpus},{lang},u{L},{wi},{nn},{k*nn + 987654.321:.6f},{lp:.6f},{0.3*nn:.6f}\n")
        if extra_lang:
            f.write("ntrex,fra,fp,0,100,0,-200,30\n")


def _write_case(td: pathlib.Path, *, base_name="llama-3.2-1b", runs=("UK-1", "UK-2", "BG-1", "BG-2"),
                eager=1e-5, gpu="A100", torch_v="2.5.1", transformers_v="4.49.0", loss_finite=True,
                digest_dup=False, dedup_missing=False, dedup_ok=True, probe_gpu=None, docs_ok=True,
                n_docs=12, overlap=99.0, drop_overlap=False, bad_overlap=None, data_n_mismatch=False,
                include_data_meta=True, token_shift_run=None, bad_kl_run=None, bad_nll_run=None,
                teach_all=False):
    base = td / "base"
    base.mkdir(parents=True, exist_ok=True)
    base_meta = dict(eager_max_abs_dlp=eager, gpu_name=gpu, model_dir=str(base / "model"),
                     info=dict(gpus=[gpu], device="cuda", torch=torch_v, transformers=transformers_v))
    (base / "meta.json").write_text(json.dumps(base_meta))
    _write_windows(base / "windows.csv")
    dirs = {"base": base}
    pin = BASES[base_name]
    for i, name in enumerate(runs):
        d = td / name
        d.mkdir(parents=True, exist_ok=True)
        meta = dict(eager_max_abs_dlp=eager, gpu_name=gpu, model_dir=str(d / "model"),
                    info=dict(gpus=[gpu], device="cuda", torch=torch_v, transformers=transformers_v))
        (d / "meta.json").write_text(json.dumps(meta))
        taught = ("ukr", "bul") if teach_all else (("ukr",) if name.startswith("UK") else ("bul",))
        ts = 0
        if token_shift_run == name:
            ts = 1
        _write_windows(d / "windows.csv", taught=() if bad_nll_run == name else taught, loss_shift=0.05,
                       token_shift=ts)
        if bad_kl_run == name:
            p = d / "windows.csv"
            lines = p.read_text().splitlines()
            outl = [lines[0]]
            for line in lines[1:]:
                parts = line.split(",")
                if parts[0] == "ntrex" and parts[1] == "eng" and parts[2] == "u64":
                    parts[5] = f"{float(parts[5]) * 1000:.6f}"
                outl.append(",".join(parts))
            p.write_text("\n".join(outl) + "\n")
        data_dir = td / f"data_{name}"
        data_dir.mkdir(parents=True, exist_ok=True)
        if not dedup_missing:
            (data_dir / "dedup_log.json").write_text(json.dumps({"final_overlap_zero": dedup_ok}))
        ov = round(overlap + 0.1 * i, 3)
        if bad_overlap is not None:
            ov = bad_overlap
        if include_data_meta:
            sl = dict(n_docs=n_docs, tokens=100_000_000, sha256=f"sha-{name}")
            if base_name == "qwen3-1.7b" or not drop_overlap:
                sl["docs_overlap_with_llama_pct"] = ov
            (data_dir / "meta.json").write_text(json.dumps(dict(
                base=dict(name=base_name, **pin), slices={name: sl})))
        tm = dict(run=name, slice=name, loss_finite=bool(loss_finite), gpu_name=probe_gpu if probe_gpu is not None else gpu,
                  docs_digest="same-digest" if digest_dup else f"digest-{name}", n_docs=n_docs,
                  data_dir=str(data_dir), base=dict(name=base_name, **pin))
        if not drop_overlap:
            tm["docs_overlap_with_llama_pct"] = ov
        if data_n_mismatch:
            tm["n_docs"] = n_docs + 1
        (d / "train_meta.json").write_text(json.dumps(tm))
        dirs[name] = d
    return dirs


def selftest() -> int:
    checks = []

    def rec(name, cond, info=""):
        checks.append((name, bool(cond), info))
        print(f"selftest {name}: {'ok' if cond else 'FAIL'} {info}", flush=True)

    def run(dirs, **kw):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = verify_gates(str(dirs["base"]), {k: str(v) for k, v in dirs.items() if k != "base"},
                              out=buf, **kw)
        return rc, buf.getvalue()

    with tempfile.TemporaryDirectory(prefix="da16_gates_") as td0:
        td = pathlib.Path(td0)

        d = _write_case(td / "ok")
        rc, out = run(d)
        rec("four_runs_pass", rc == 0 and "RESULT: PASS" in out and all(f"PASS {g}" in out for g in GATES))
        rec("no_kl_or_did_printed", "987654" not in out and "did" not in out.replace("divided", "").lower()
            and "ratio" not in out.lower())

        d = _write_case(td / "qwen", base_name="qwen3-1.7b")
        rc, out = run(d, base="qwen3-1.7b")
        rec("second_base_pass", rc == 0 and "RESULT: PASS" in out)
        # inferred base when --base omitted
        rc, out = run(d)
        rec("second_base_inferred_pass", rc == 0 and "RESULT: PASS" in out)

        d = _write_case(td / "three", runs=("UK-1", "UK-2", "BG-1"))
        rc, out = run(d)
        rec("three_runs_bg2_cut_pass", rc == 0 and "RESULT: PASS" in out and "BG-2 cut" in out)

        d = _write_case(td / "badruns", runs=("UK-1", "UK-2", "BG-1", "XX"))
        rc, out = run(d)
        rec("bad_run_set_caught", rc == 1 and "FAIL runs" in out)

        d = _write_case(td / "eager", eager=0.01)
        rc, out = run(d)
        rec("eager_caught", rc == 1 and "FAIL eager" in out and "987654" not in out)

        d = _write_case(td / "tok", token_shift_run="UK-1")
        rc, out = run(d)
        rec("tokens_caught", rc == 1 and "FAIL tokens" in out)

        d = _write_case(td / "kl", bad_kl_run="UK-2")
        rc, out = run(d)
        rec("kl_falling_caught", rc == 1 and "FAIL kl_falling" in out and "987654" not in out)

        d = _write_case(td / "nll", bad_nll_run="BG-1")
        rc, out = run(d)
        rec("nll_gate_caught", rc == 1 and "FAIL nll_gate" in out)

        d = _write_case(td / "finite", loss_finite=False)
        rc, out = run(d)
        rec("loss_finite_caught", rc == 1 and "FAIL loss_finite" in out)

        d = _write_case(td / "dedmiss", dedup_missing=True)
        rc, out = run(d)
        rec("dedup_missing_caught", rc == 1 and "FAIL dedup" in out)

        d = _write_case(td / "dedfalse", dedup_ok=False)
        rc, out = run(d)
        rec("dedup_false_caught", rc == 1 and "FAIL dedup" in out)

        d = _write_case(td / "gpumeas")
        # corrupt only one run's torch version
        p = d["BG-1"] / "meta.json"
        m = json.loads(p.read_text())
        m["info"]["torch"] = "0.0"
        p.write_text(json.dumps(m))
        rc, out = run(d)
        rec("measurement_gpu_versions_caught", rc == 1 and "FAIL gpus" in out)

        d = _write_case(td / "gputrain")
        p = d["UK-2"] / "train_meta.json"; m = json.loads(p.read_text()); m["gpu_name"] = "L4"; p.write_text(json.dumps(m))
        rc, out = run(d)
        rec("training_gpu_caught", rc == 1 and "FAIL gpus" in out)

        d = _write_case(td / "probe")
        probe = td / "probe_train_meta.json"
        probe.write_text(json.dumps(dict(gpu_name="L4")))
        rc, out = run(d, probe_train_meta=str(probe))
        rec("probe_gpu_mismatch_caught", rc == 1 and "FAIL gpus" in out)
        probe.write_text(json.dumps(dict(gpu_name="A100")))
        rc, out = run(d, probe_train_meta=str(probe))
        rec("probe_gpu_match_pass", rc == 0 and "RESULT: PASS" in out)

        d = _write_case(td / "digest", digest_dup=True)
        rc, out = run(d)
        rec("duplicate_docs_digest_caught", rc == 1 and "FAIL gpus" in out)

        d = _write_case(td / "qbase", base_name="qwen3-1.7b")
        rc, out = run(d, base="llama-3.2-1b")
        rec("wrong_second_base_caught", rc == 1 and "FAIL base" in out)

        d = _write_case(td / "qnodocs", base_name="qwen3-1.7b", drop_overlap=True)
        rc, out = run(d)
        rec("second_base_missing_overlap_caught", rc == 1 and "FAIL docs" in out)

        d = _write_case(td / "qnonds", base_name="qwen3-1.7b", n_docs=0)
        rc, out = run(d)
        rec("missing_n_docs_caught", rc == 1 and "FAIL docs" in out)

        d = _write_case(td / "qover", base_name="qwen3-1.7b", bad_overlap=120.0)
        rc, out = run(d)
        rec("overlap_out_of_range_caught", rc == 1 and "FAIL docs" in out)

        d = _write_case(td / "qmis", base_name="qwen3-1.7b", data_n_mismatch=True)
        rc, out = run(d)
        rec("data_meta_n_docs_mismatch_caught", rc == 1 and "FAIL docs" in out)

        d = _write_case(td / "qbaddata", base_name="qwen3-1.7b")
        p = d["UK-1"] / "train_meta.json"
        tm = json.loads(p.read_text())
        dp = pathlib.Path(tm["data_dir"]) / "meta.json"
        dm = json.loads(dp.read_text()); dm["base"]["name"] = "llama-3.2-1b"; dp.write_text(json.dumps(dm))
        rc, out = run(d)
        rec("data_meta_base_mismatch_caught", rc == 1 and "FAIL base" in out)

        d = _write_case(td / "nomiss")
        (d["base"] / "meta.json").unlink()
        rc, out = run(d)
        rec("missing_base_meta_caught", rc == 1 and "FAIL eager" in out and "RESULT: FAIL" in out)

    ok = all(c[1] for c in checks)
    print(f"selftest RESULT: {'PASS' if ok else 'FAIL'} ({sum(c[1] for c in checks)}/{len(checks)} checks)")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-dir")
    ap.add_argument("--runs", help="UK-1=DIR,UK-2=DIR,BG-1=DIR[,BG-2=DIR]")
    ap.add_argument("--base", choices=tuple(BASES))
    ap.add_argument("--probe-train-meta")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("selftest_word", nargs="?")
    a = ap.parse_args()
    if a.selftest or a.selftest_word == "selftest":
        return selftest()
    if not a.base_dir or not a.runs:
        ap.error("--base-dir and --runs are required unless selftest is given")
    runs = {}
    for part in a.runs.split(","):
        if "=" not in part:
            ap.error("--runs must be NAME=DIR pairs separated by commas")
        name, d = part.split("=", 1)
        runs[name.strip()] = d.strip()
    return verify_gates(a.base_dir, runs, base=a.base, probe_train_meta=a.probe_train_meta)


if __name__ == "__main__":
    sys.exit(main())
