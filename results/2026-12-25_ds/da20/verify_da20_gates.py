#!/usr/bin/env python3
"""Blind gate verifier for D-A20 after Kaggle (gates only; no verdict, no KL/did/delta numbers printed).

Usage:
  python3 verify_da20_gates.py --dirs llama-3.1-8b=DIR,pllum-8b=DIR,krikri-8b=DIR
  python3 verify_da20_gates.py selftest   (or --selftest)

Checks only the gates of agy_core_30.txt: eager, KL falls with L (checked without printing any KL value),
tokens (PLLuM == base; Krikri == base on EN/PL in both corpora), sha256 of all ids incl. ids_overrides for
Krikri WMT eng/pol, split == True, gpu_names (both Tesla T4), peak_memory_allocated (cuda:0 and cuda:1),
krikri_vocab_check (if ok: false prints the window-29 warning), NLL(PLLuM,pol) < NLL(base,pol) and
NLL(Krikri,ell) < NLL(base,ell). Prints PASS/FAIL per gate, reasons on failure, exit 0/1.
Does NOT import verdict; does NOT print KL values or did/delta.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import io
import json
import math
import pathlib
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[3]
MODELS = ("llama-3.1-8b", "pllum-8b", "krikri-8b")
IDS_GROUP = {"llama-3.1-8b": "llama3", "pllum-8b": "llama3", "krikri-8b": "krikri"}
OVERRIDES = {"wmt24pp_eng": "llama3", "wmt24pp_pol": "llama3"}
LANGS8 = ("eng", "ukr", "bul", "pol", "deu", "ces", "tur", "ell")
LEVELS = (8, 11, 16, 23, 32, 64)
CORPORA = ("ntrex", "wmt24pp")
GATES = ("eager", "kl_falling", "tokens_pllum", "tokens_krikri", "ids_sha256", "split",
         "gpu_names", "peak_memory_allocated", "krikri_vocab_check", "nll_gate")


def sha256_file(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load_windows(d: pathlib.Path) -> dict:
    """{corpus: {lang: {scheme: {"n": [...], "kl": [...], "lp": [...]}}}}; no values printed anywhere."""
    p = d / "windows.csv"
    if not p.exists():
        raise FileNotFoundError(f"missing {p}")
    rows: dict = {}
    with open(p, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r.get("variant") and r["variant"] != "a":
                continue
            c, lang, sch = r["corpus"], r["lang"], r["scheme"]
            w = int(r["window"])
            kl = float(r["kl"]) if "kl" in r and r.get("kl", "") != "" else float(r["kl_sum"])
            lp = float(r["lp_fp_sum"]) if r.get("lp_fp_sum", "") != "" else 0.0
            d0 = rows.setdefault(c, {}).setdefault(lang, {}).setdefault(sch, {})
            d0[w] = (float(r["n"]), kl, lp)
    out: dict = {}
    for c, by_lang in rows.items():
        out[c] = {}
        for lang, by_s in by_lang.items():
            out[c][lang] = {}
            for sch, by_w in by_s.items():
                ws = sorted(by_w)
                out[c][lang][sch] = dict(
                    n=[by_w[w][0] for w in ws], kl=[by_w[w][1] for w in ws], lp=[by_w[w][2] for w in ws])
    return out


def resolve_ids(repo_root: pathlib.Path, corpus: str, group: str, lang: str) -> tuple[pathlib.Path, pathlib.Path, str]:
    """Same lookup as bits_measure.read_ids: primary results/2026-12-22_bits/ids, then support fallback."""
    prefix = "wmt24pp" if corpus == "wmt24pp" else "ntrex"
    fn = f"{prefix}_{group}_{lang}.ids"
    primary = repo_root / "results/2026-12-22_bits/ids" / fn
    if primary.exists():
        return primary, repo_root / "results/2026-12-22_bits/ids_meta.json", fn
    if corpus == "wmt24pp":
        base = repo_root / "results/2026-12-22_support/wmt24pp/ids"
        meta = repo_root / "results/2026-12-22_support/wmt24pp/ids_meta.json"
    else:
        base = repo_root / "results/2026-12-22_support/ids"
        meta = repo_root / "results/2026-12-22_support/ids_meta.json"
    return base / fn, meta, fn


def eager_value(m: dict):
    if "eager_max_abs_dlp" in m:
        try:
            return float(m["eager_max_abs_dlp"])
        except Exception:
            return None
    runs = m.get("runs")
    if isinstance(runs, dict) and runs:
        vals = []
        for r in runs.values():
            if isinstance(r, dict) and r.get("eager_max_abs_dlp") is not None:
                try:
                    vals.append(float(r["eager_max_abs_dlp"]))
                except Exception:
                    return None
        if vals:
            return max(vals)
    return None


def verify_gates(dirs: dict[str, str], ids_root: pathlib.Path | None = None, out=None) -> int:
    out = out if out is not None else sys.stdout
    ids_root = ids_root or ROOT
    reasons: dict[str, list[str]] = {g: [] for g in GATES}
    warnings: list[str] = []

    if set(dirs.keys()) != set(MODELS):
        print(f"FAIL dirs: expected keys {list(MODELS)}, got {sorted(dirs)}", file=out)
        print("RESULT: FAIL", file=out)
        return 1

    metas: dict[str, dict] = {}
    loaded: dict[tuple[str, str], dict] = {}
    for name in MODELS:
        d = pathlib.Path(dirs[name])
        try:
            m = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        except Exception as e:
            for g in GATES[1:]:
                reasons[g].append(f"{name}: cannot read meta.json ({e})")
            continue
        metas[name] = m
        try:
            w = load_windows(d)
        except Exception as e:
            for g in ("kl_falling", "tokens_pllum", "tokens_krikri", "nll_gate"):
                reasons[g].append(f"{name}: cannot read windows.csv ({e})")
            continue
        for corpus in CORPORA:
            if corpus not in w:
                for g in ("kl_falling", "tokens_pllum", "tokens_krikri", "nll_gate"):
                    reasons[g].append(f"{name}/{corpus}: missing corpus")
                continue
            loaded[name, corpus] = w[corpus]

    # contract: split == True, regime == legacy32, ids_group expected
    for name in MODELS:
        m = metas.get(name)
        if m is None:
            reasons["split"].append(f"{name}: meta missing")
            continue
        if m.get("split") is not True:
            reasons["split"].append(f"{name}: split is not true")
        if m.get("regime") != "legacy32":
            reasons["split"].append(f"{name}: regime is not legacy32")
        if m.get("ids_group") != IDS_GROUP[name]:
            reasons["split"].append(f"{name}: ids_group is not {IDS_GROUP[name]}")

    # eager < 1e-3
    for name in MODELS:
        m = metas.get(name)
        if m is None:
            reasons["eager"].append(f"{name}: meta missing")
            continue
        ev = eager_value(m)
        if ev is None:
            reasons["eager"].append(f"{name}: eager gate missing")
        elif not math.isfinite(ev) or ev >= 1e-3:
            reasons["eager"].append(f"{name}: eager gate failed")

    # KL falls with L (never print KL values)
    for name in MODELS:
        for corpus in CORPORA:
            w = loaded.get((name, corpus))
            if w is None:
                reasons["kl_falling"].append(f"{name}/{corpus}: data missing")
                continue
            for lang in LANGS8:
                if lang not in w:
                    reasons["kl_falling"].append(f"{name}/{corpus}/{lang}: language missing")
                    continue
                ww = w[lang]
                if "fp" not in ww:
                    reasons["kl_falling"].append(f"{name}/{corpus}/{lang}: fp missing")
                for L in LEVELS:
                    if f"u{L}" not in ww:
                        reasons["kl_falling"].append(f"{name}/{corpus}/{lang}: scheme u{L} missing")
                        break
                    if len(ww[f"u{L}"]["kl"]) != 32:
                        reasons["kl_falling"].append(f"{name}/{corpus}/{lang}: u{L} not 32 windows")
                        break
                else:
                    ks = [sum(ww[f"u{L}"]["kl"]) for L in LEVELS]
                    if not all(math.isfinite(x) for x in ks):
                        reasons["kl_falling"].append(f"{name}/{corpus}/{lang}: non-finite KL")
                    elif not all(ks[i + 1] < ks[i] for i in range(len(ks) - 1)):
                        reasons["kl_falling"].append(f"{name}/{corpus}/{lang}: KL not falling with L")

    # tokens: PLLuM == base all languages; Krikri == base on eng and pol, both corpora
    def tokens(gate: str, model: str, langs: tuple[str, ...]):
        for corpus in CORPORA:
            ref = loaded.get(("llama-3.1-8b", corpus))
            w = loaded.get((model, corpus))
            if ref is None or w is None:
                reasons[gate].append(f"{model}/{corpus}: data missing")
                continue
            for lang in langs:
                if lang not in ref or lang not in w or "fp" not in ref[lang] or "fp" not in w[lang]:
                    reasons[gate].append(f"{model}/{corpus}/{lang}: fp/tokens missing")
                    continue
                if ref[lang]["fp"]["n"] != w[lang]["fp"]["n"]:
                    reasons[gate].append(f"tokens differ {model} vs base {corpus}/{lang}")

    tokens("tokens_pllum", "pllum-8b", LANGS8)
    tokens("tokens_krikri", "krikri-8b", ("eng", "pol"))

    # ids sha256 (all llama3 and krikri ids both corpora, incl overrides) + krikri ids_overrides
    id_meta_cache: dict[pathlib.Path, dict] = {}

    def get_ids_meta(p: pathlib.Path):
        if p not in id_meta_cache:
            try:
                id_meta_cache[p] = json.loads(p.read_text(encoding="utf-8"))
            except Exception as e:
                id_meta_cache[p] = {"_error": str(e)}
        return id_meta_cache[p]

    for corpus in CORPORA:
        for group in ("llama3", "krikri"):
            for lang in LANGS8:
                fp, mp, fn = resolve_ids(ids_root, corpus, group, lang)
                if not fp.exists():
                    reasons["ids_sha256"].append(f"{corpus}/{group}/{lang}: missing {fn}")
                    continue
                meta = get_ids_meta(mp)
                if "_error" in meta:
                    reasons["ids_sha256"].append(f"{corpus}/{group}: cannot read ids_meta")
                    continue
                gm = meta.get("groups", {}).get(group)
                if not gm:
                    reasons["ids_sha256"].append(f"{corpus}/{group}: no group in ids_meta")
                    continue
                expected = gm.get("files", {}).get(fn, {}).get("sha256")
                if expected is None:
                    reasons["ids_sha256"].append(f"{corpus}/{group}: ids_meta missing {fn}")
                elif sha256_file(fp) != expected:
                    reasons["ids_sha256"].append(f"{corpus}/{group}: sha256 mismatch {fn}")
    mk = metas.get("krikri-8b")
    if mk is None:
        reasons["ids_sha256"].append("krikri-8b: meta missing")
    elif mk.get("ids_overrides") != OVERRIDES:
        reasons["ids_sha256"].append("krikri-8b: ids_overrides for wmt24pp eng/pol (llama3) missing or wrong")

    # gpu_names: both Tesla T4, same two cards for all models
    gpu_sets = []
    for name in MODELS:
        m = metas.get(name)
        if m is None:
            reasons["gpu_names"].append(f"{name}: meta missing")
            continue
        gn = m.get("gpu_names")
        if not isinstance(gn, list) or len(gn) != 2:
            reasons["gpu_names"].append(f"{name}: expected two gpu_names")
            continue
        if not all(isinstance(x, str) and "t4" in x.lower().replace(" ", "") for x in gn):
            reasons["gpu_names"].append(f"{name}: GPU names are not Tesla T4")
        gpu_sets.append(tuple(gn))
        info = m.get("info") if isinstance(m.get("info"), dict) else {}
        if info.get("gpus") and tuple(info["gpus"]) != tuple(gn):
            reasons["gpu_names"].append(f"{name}: info.gpus differs from gpu_names")
        if not info.get("torch") or not info.get("transformers"):
            reasons["gpu_names"].append(f"{name}: incomplete hardware meta")
    if len(set(gpu_sets)) > 1:
        reasons["gpu_names"].append("different GPU names across models")

    # peak memory cuda:0/cuda:1
    for name in MODELS:
        m = metas.get(name)
        if m is None:
            reasons["peak_memory_allocated"].append(f"{name}: meta missing")
            continue
        peaks = m.get("peak_memory_allocated")
        if not isinstance(peaks, dict):
            reasons["peak_memory_allocated"].append(f"{name}: peak_memory_allocated missing")
        else:
            for k in ("cuda:0", "cuda:1"):
                v = peaks.get(k)
                if v is None or not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(float(v)) or float(v) < 0:
                    reasons["peak_memory_allocated"].append(f"{name}: missing/invalid peak_memory_allocated {k}")
        if not m.get("peak_memory_target_window"):
            reasons["peak_memory_allocated"].append(f"{name}: missing peak_memory_target_window")

    # krikri_vocab_check
    if mk is None:
        reasons["krikri_vocab_check"].append("krikri-8b: meta missing")
    else:
        vc = mk.get("krikri_vocab_check")
        if not isinstance(vc, dict) or "ok" not in vc:
            reasons["krikri_vocab_check"].append("krikri-8b: krikri_vocab_check missing")
        elif not bool(vc.get("ok")):
            warnings.append("krikri_vocab_check ok=false: verdict will remove wmt24pp pol window 29 in all three models")

    # NLL gates on WMT24++: PLLuM pol < base pol; Krikri ell < base ell (total -sum(lp); never print values)
    def nll_total(corpus: str, model: str, lang: str):
        w = loaded.get((model, corpus))
        if w is None or lang not in w or "fp" not in w[lang]:
            return None
        return -sum(w[lang]["fp"]["lp"])

    wb = loaded.get(("llama-3.1-8b", "wmt24pp"))
    wp = loaded.get(("pllum-8b", "wmt24pp"))
    wk = loaded.get(("krikri-8b", "wmt24pp"))
    if wb is None or wp is None or wk is None:
        reasons["nll_gate"].append("missing WMT24++ data for NLL gate")
    else:
        nb = nll_total("wmt24pp", "llama-3.1-8b", "pol")
        np_ = nll_total("wmt24pp", "pllum-8b", "pol")
        if nb is None or np_ is None:
            reasons["nll_gate"].append("missing WMT24++ pol data for NLL gate")
        elif not np_ < nb:
            reasons["nll_gate"].append("NLL gate: PLLuM pol not lower than base pol")
        nb2 = nll_total("wmt24pp", "llama-3.1-8b", "ell")
        nk = nll_total("wmt24pp", "krikri-8b", "ell")
        if nb2 is None or nk is None:
            reasons["nll_gate"].append("missing WMT24++ ell data for NLL gate")
        elif not nk < nb2:
            reasons["nll_gate"].append("NLL gate: Krikri ell not lower than base ell")

    failed = False
    for g in GATES:
        status = "FAIL" if reasons[g] else "PASS"
        if status == "FAIL":
            failed = True
        print(f"{status} {g}", file=out)
    for wmsg in warnings:
        print(f"WARNING: {wmsg}", file=out)
    if failed:
        print("REASONS:", file=out)
        for g in GATES:
            for r in reasons[g]:
                print(f"- {g}: {r}", file=out)
    print(f"RESULT: {'FAIL' if failed else 'PASS'}", file=out)
    return 1 if failed else 0


# ---------------------------------------------------------------- synthetic selftest

def _write_tree(td: pathlib.Path, *, eager: float = 1e-5, kl_ok: bool = True, pllum_tok_ok: bool = True,
                krikri_tok_ok: bool = True, split: bool = True, gpu_names=("Tesla T4", "Tesla T4"),
                peak=True, vocab_ok=True, vocab_present: bool = True, overrides_present: bool = True,
                nll_pllum_ok: bool = True, nll_krikri_ok: bool = True, bad_sha: bool = False):
    dirs = {}
    for name in MODELS:
        d = td / "runs" / name
        d.mkdir(parents=True, exist_ok=True)
        dirs[name] = str(d)
        meta = dict(
            run=name, model_dir=f"/tmp/model", stage="cache", regime="legacy32", device="cuda",
            gpu_name=gpu_names[0] if gpu_names else None, gpu_names=list(gpu_names), split=bool(split),
            peak_memory_target_window="wmt24pp_krikri_ell_8",
            peak_memory_allocated={"cuda:0": 9_000_000_000, "cuda:1": 8_500_000_000} if peak else {},
            rot_pre=0, rot_seed=0, ids_group=IDS_GROUP[name], rows_per_batch=5,
            info=dict(gpus=list(gpu_names), device="cuda", torch="2.8", transformers="5.14.1"),
            corpora={c: list(LANGS8) for c in CORPORA},
            schemes=[f"u{L}" for L in LEVELS], eager_max_abs_dlp=eager, n_eager_windows=2,
        )
        if name == "krikri-8b":
            if vocab_present:
                meta["krikri_vocab_check"] = dict(ok=bool(vocab_ok), n_tokens=128256)
            if overrides_present:
                meta["ids_overrides"] = dict(OVERRIDES)
        (d / "meta.json").write_text(json.dumps(meta))
        with open(d / "windows.csv", "w", encoding="utf-8") as f:
            f.write("corpus,lang,scheme,window,n,kl_sum,lp_fp_sum,p2_sum\n")
            for corpus in CORPORA:
                for lang in LANGS8:
                    nval = 200
                    if name == "pllum-8b" and not pllum_tok_ok and corpus == "ntrex" and lang == "deu":
                        nval = 201
                    if name == "krikri-8b" and not krikri_tok_ok and corpus == "wmt24pp" and lang == "pol":
                        nval = 201
                    if name == "krikri-8b" and lang == "ell":
                        nval = 150  # Krikri may differ on ell (allowed by token gate)
                    nll_factor = 1.0
                    if name == "pllum-8b" and lang == "pol" and not nll_pllum_ok:
                        nll_factor = 1.1
                    if name == "pllum-8b" and lang == "pol" and nll_pllum_ok:
                        nll_factor = 0.9
                    if name == "krikri-8b" and lang == "ell" and not nll_krikri_ok:
                        nll_factor = 1.1
                    if name == "krikri-8b" and lang == "ell" and nll_krikri_ok:
                        nll_factor = 0.9
                    lp = -200.0 * nll_factor
                    for wi in range(32):
                        f.write(f"{corpus},{lang},fp,{wi},{nval},0,{lp:.6f},{0.3*nval:.6f}\n")
                        for i, L in enumerate(LEVELS):
                            # distinctive KL scale: must never appear in verifier output
                            kl = 987654.321 * (8.0 / L) * (1000.0 if (not kl_ok and i == 1) else 1.0)
                            f.write(f"{corpus},{lang},u{L},{wi},{nval},{kl:.6f},{lp:.6f},{0.3*nval:.6f}\n")
    # minimal ids tree matching the lookup in resolve_ids
    ids_root = td / "repo"
    todo = {
        "results/2026-12-22_bits/ids": ("llama3", "ntrex", "results/2026-12-22_bits/ids_meta.json"),
        "results/2026-12-22_support/ids": ("krikri", "ntrex", "results/2026-12-22_support/ids_meta.json"),
        "results/2026-12-22_support/wmt24pp/ids": (None, "wmt24pp", "results/2026-12-22_support/wmt24pp/ids_meta.json"),
    }
    for rel, (only_group, corpus, mp) in todo.items():
        d = ids_root / rel
        d.mkdir(parents=True, exist_ok=True)
        meta_path = ids_root / mp
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {"groups": {}}
        groups = [only_group] if only_group else ["llama3", "krikri"]
        for g in groups:
            gm = meta["groups"].setdefault(g, {"files": {}})
            for lang in LANGS8:
                fn = f"{corpus}_{g}_{lang}.ids"
                orig = f"1 2 3 {corpus} {g} {lang}\n".encode()
                content = orig
                if bad_sha and corpus == "wmt24pp" and g == "llama3" and lang == "pol":
                    content = b"1 2 3 corrupt\n"
                (d / fn).write_bytes(content)
                gm["files"][fn] = {"sha256": hashlib.sha256(orig).hexdigest()}
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        meta_path.write_text(json.dumps(meta))
    return dirs, ids_root


def selftest() -> int:
    checks = []

    def rec(name, cond, info=""):
        checks.append((name, bool(cond), info))
        print(f"selftest {name}: {'ok' if cond else 'FAIL'} {info}", flush=True)

    def run(dirs, ids_root):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = verify_gates(dirs, ids_root=ids_root, out=buf)
        return rc, buf.getvalue()

    with tempfile.TemporaryDirectory(prefix="da20_gates_") as td0:
        td = pathlib.Path(td0)
        dirs, ir = _write_tree(td / "base")
        rc, out = run(dirs, ir)
        rec("synthetic_pass", rc == 0 and "RESULT: PASS" in out and all(f"PASS {g}" in out for g in GATES), out.splitlines()[:3])
        rec("no_kl_numbers_printed", "987654" not in out and "987654.321" not in out and "did" not in out.lower() and "delta" not in out.lower())

        # corrupted eager
        d, i = _write_tree(td / "eager", eager=0.01)
        rc, out = run(d, i)
        rec("eager_caught", rc == 1 and "FAIL eager" in out and "REASONS:" in out)

        # KL not falling with L (only one kl value breaks monotonicity)
        d, i = _write_tree(td / "kl", kl_ok=False)
        rc, out = run(d, i)
        rec("kl_not_falling_caught", rc == 1 and "FAIL kl_falling" in out and "987654" not in out and "1.0" not in out.replace("u1", ""))

        # tokens PLLuM != base
        d, i = _write_tree(td / "tok_pllum", pllum_tok_ok=False)
        rc, out = run(d, i)
        rec("tokens_pllum_caught", rc == 1 and "FAIL tokens_pllum" in out)

        # tokens Krikri != base on EN/PL
        d, i = _write_tree(td / "tok_krikri", krikri_tok_ok=False)
        rc, out = run(d, i)
        rec("tokens_krikri_caught", rc == 1 and "FAIL tokens_krikri" in out)

        # ids sha mismatch and ids_overrides missing
        d, i = _write_tree(td / "sha", bad_sha=True)
        rc, out = run(d, i)
        rec("ids_sha_caught", rc == 1 and "FAIL ids_sha256" in out and "sha256 mismatch" in out)
        d, i = _write_tree(td / "ovr", overrides_present=False)
        rc, out = run(d, i)
        rec("ids_override_missing_caught", rc == 1 and "FAIL ids_sha256" in out)

        # split false
        d, i = _write_tree(td / "split", split=False)
        rc, out = run(d, i)
        rec("split_caught", rc == 1 and "FAIL split" in out)

        # gpu names wrong (L4 instead of second T4) and differ across models not needed
        d, i = _write_tree(td / "gpu", gpu_names=("Tesla T4", "NVIDIA L4"))
        rc, out = run(d, i)
        rec("gpu_names_caught", rc == 1 and "FAIL gpu_names" in out)

        # peak missing cuda:1
        d, i = _write_tree(td / "peak", peak=False)
        rc, out = run(d, i)
        rec("peak_memory_caught", rc == 1 and "FAIL peak_memory_allocated" in out)

        # vocab ok=false -> warning about window 29, still PASS/exit 0
        d, i = _write_tree(td / "vocab_false", vocab_ok=False)
        rc, out = run(d, i)
        rec("vocab_false_warns_pass", rc == 0 and "PASS krikri_vocab_check" in out and "WARNING:" in out
            and "wmt24pp pol window 29" in out and "RESULT: PASS" in out)

        # vocab missing -> fail
        d, i = _write_tree(td / "vocab_missing", vocab_present=False)
        rc, out = run(d, i)
        rec("vocab_missing_caught", rc == 1 and "FAIL krikri_vocab_check" in out)

        # NLL gates
        d, i = _write_tree(td / "nll_pllum", nll_pllum_ok=False)
        rc, out = run(d, i)
        rec("nll_pllum_caught", rc == 1 and "FAIL nll_gate" in out and "PLLuM pol" in out)
        d, i = _write_tree(td / "nll_krikri", nll_krikri_ok=False)
        rc, out = run(d, i)
        rec("nll_krikri_caught", rc == 1 and "FAIL nll_gate" in out and "Krikri ell" in out)

        # wrong dirs keys
        rc, out = run({"llama-3.1-8b": dirs["llama-3.1-8b"]}, ir)
        rec("dirs_keys_caught", rc == 1 and "FAIL dirs" in out)

    ok = all(c[1] for c in checks)
    print(f"selftest RESULT: {'PASS' if ok else 'FAIL'} ({sum(c[1] for c in checks)}/{len(checks)} checks)")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dirs", help="llama-3.1-8b=DIR,pllum-8b=DIR,krikri-8b=DIR")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("selftest_word", nargs="?")
    a = ap.parse_args()
    if a.selftest or a.selftest_word == "selftest":
        return selftest()
    if not a.dirs:
        ap.error("--dirs is required unless selftest is given")
    dirs = {}
    for part in a.dirs.split(","):
        if "=" not in part:
            ap.error(f"bad --dirs item: {part}")
        k, v = part.split("=", 1)
        dirs[k.strip()] = v.strip()
    return verify_gates(dirs)


if __name__ == "__main__":
    sys.exit(main())
