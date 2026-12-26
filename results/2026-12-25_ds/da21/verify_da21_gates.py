#!/usr/bin/env python3
"""Blind gate verifier for D-A21 (Qwen3-8B-DE / Qwen3-8B-FR on Qwen3-8B-Base, CoT-SFT).

Usage:
  python3 verify_da21_gates.py --dirs qwen3-8b=DIR,qwen3-8b-de=DIR,qwen3-8b-fr=DIR [--ids-root ROOT]
  python3 verify_da21_gates.py selftest   (or --selftest)

Gates: exact three model dirs; regime legacy32; ids_group qwen_nobos; eager <1e-3; complete and identical
GPU/torch/transformers across all three models; both corpora NTREX and WMT24++ with 9 languages (eng,deu,fra,
pol,ces,bul,tur,ell,ukr), schemes fp + u8..u64, 32 windows each; KL falls with L (finite; values not printed);
identical fp token counts across all three models for every window/language; committed qwen_nobos ids files for
all 18 files (9 NTREX + 9 WMT24++) present and sha256 matches ids_meta.json; cross NLL gate on WMT24++:
NLL(DE,deu) < NLL(FR,deu) and NLL(FR,fra) < NLL(DE,fra) (no numbers/ratios printed).
Loads windows.csv / compact windows.csv (variant a only) / raw <corpus>_<lang>.csv layouts.
Prints PASS/FAIL per gate, REASONS, exit 0/1. Never prints KL/did/ratio or NLL values; selftest uses synthetic
directories only.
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
LANGS9 = ("eng", "deu", "fra", "pol", "ces", "bul", "tur", "ell", "ukr")
MODELS = ("qwen3-8b", "qwen3-8b-de", "qwen3-8b-fr")
IDS_GROUP = "qwen_nobos"
LEVELS = (8, 11, 16, 23, 32, 64)
GATES = ("dirs", "regime", "ids_group", "eager", "hardware", "shape", "ids", "kl_falling", "tokens", "nll_gate")


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def load_windows(path: pathlib.Path, corpus: str | None = None) -> dict:
    rows: dict = {}
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r.get("variant") and r["variant"] != "a":
                continue
            c = r.get("corpus") or corpus
            if c is None or (corpus is not None and c != corpus):
                continue
            lang, sch = r["lang"], r["scheme"]
            try:
                w = int(r["window"])
                n = int(r["n"])
                kl = float(r["kl"]) if "kl" in r and r.get("kl", "") != "" else float(r["kl_sum"])
                if "lp_fp_sum" in r and r.get("lp_fp_sum", "") != "":
                    lp = float(r["lp_fp_sum"])
                elif "nfp" in r and r.get("nfp", "") != "":
                    lp = -float(r["nfp"])
                else:
                    lp = 0.0
            except Exception:
                continue
            rows.setdefault(c, {}).setdefault(lang, {}).setdefault(sch, {})[w] = (n, kl, lp)
    return rows


def load_measure_dir(d: pathlib.Path, corpus: str) -> dict:
    if (d / "windows.csv").exists():
        return load_windows(d / "windows.csv", corpus).get(corpus, {})
    files = sorted(d.glob(f"{corpus}_*.csv"))
    if not files:
        raise FileNotFoundError(f"no windows.csv or {corpus}_*.csv in {d}")
    out: dict = {}
    for f in files:
        part = load_windows(f, corpus).get(corpus, {})
        for lang, bys in part.items():
            out.setdefault(lang, {})
            for sch, byw in bys.items():
                out[lang].setdefault(sch, {}).update(byw)
    if not out:
        raise FileNotFoundError(f"no {corpus} rows in {d}")
    return out


def meta_hw(m: dict):
    info = m.get("info", {}) if isinstance(m.get("info"), dict) else {}
    gpus = info.get("gpus")
    gpu = tuple(gpus) if gpus else ((info.get("device"),) if info.get("device") else ())
    gpu_name = m.get("gpu_name") if isinstance(m, dict) else None
    if not gpu and gpu_name:
        gpu = (gpu_name,)
    if not gpu_name and len(gpu) == 1:
        gpu_name = gpu[0]
    return gpu, gpu_name, info.get("torch"), info.get("transformers")


def eager_value(m: dict) -> float | None:
    if "eager_max_abs_dlp" in m:
        try:
            return float(m["eager_max_abs_dlp"])
        except Exception:
            return None
    runs = m.get("runs")
    if isinstance(runs, dict) and runs:
        vals = []
        for r in runs.values():
            if not isinstance(r, dict) or r.get("eager_max_abs_dlp") is None:
                return None
            try:
                vals.append(float(r["eager_max_abs_dlp"]))
            except Exception:
                return None
        if vals:
            return max(vals)
    return None


def check_ids(root: pathlib.Path) -> list[str]:
    reasons = []
    nt_dir = root / "results/2026-12-22_bits/ids"
    nt_meta = root / "results/2026-12-22_bits/ids_meta.json"
    wmt_dir = root / "results/2026-12-22_support/wmt24pp/ids"
    wmt_meta = root / "results/2026-12-22_support/wmt24pp/ids_meta.json"
    for ids_dir, meta_p, prefix in ((nt_dir, nt_meta, "ntrex"), (wmt_dir, wmt_meta, "wmt24pp")):
        if not meta_p.exists():
            reasons.append(f"missing ids_meta for {prefix}")
            continue
        try:
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
        except Exception:
            reasons.append(f"unreadable ids_meta for {prefix}")
            continue
        gm = (meta.get("groups") or {}).get(IDS_GROUP)
        if not isinstance(gm, dict):
            reasons.append(f"{prefix}: ids_meta missing group {IDS_GROUP}")
            continue
        files = gm.get("files") or {}
        for lang in LANGS9:
            fn = f"{prefix}_{IDS_GROUP}_{lang}.ids"
            fp = ids_dir / fn
            if not fp.exists():
                reasons.append(f"{prefix}: missing {fn}")
            elif fn not in files:
                reasons.append(f"{prefix}: ids_meta missing {fn}")
            else:
                try:
                    h = sha256_text(fp.read_text(encoding="utf-8"))
                    if h != files[fn].get("sha256"):
                        reasons.append(f"{prefix}: sha256 mismatch {fn}")
                except Exception:
                    reasons.append(f"{prefix}: cannot read {fn}")
    return reasons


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


def verify_gates(dirs: dict[str, str], ids_root: str | pathlib.Path | None = None, out=None) -> int:
    out = out if out is not None else sys.stdout
    reasons: dict[str, list[str]] = {g: [] for g in GATES}
    if set(dirs) != set(MODELS):
        reasons["dirs"].append("expected exact dirs qwen3-8b,qwen3-8b-de,qwen3-8b-fr")
        for g in GATES[1:]:
            reasons[g].append("not evaluated: model dirs invalid")
        _print(out, reasons)
        return 1

    loaded, metas = {}, {}
    for name in MODELS:
        d = pathlib.Path(dirs[name])
        try:
            meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
            metas[name] = meta
        except Exception:
            for g in ("regime", "ids_group", "eager", "hardware"):
                reasons[g].append(f"{name}: cannot read meta.json")
            meta = None
        for corpus in ("ntrex", "wmt24pp"):
            try:
                if (d / "windows.csv").exists() or list(d.glob(f"{corpus}_*.csv")):
                    loaded[name, corpus] = load_measure_dir(d, corpus)
                else:
                    loaded[name, corpus] = {}
                    reasons["shape"].append(f"{name}/{corpus}: no windows data")
            except Exception:
                loaded[name, corpus] = {}
                reasons["shape"].append(f"{name}/{corpus}: cannot load windows")
                reasons["kl_falling"].append(f"{name}/{corpus}: cannot load windows")
                reasons["tokens"].append(f"{name}/{corpus}: cannot load windows")
                if corpus == "wmt24pp":
                    reasons["nll_gate"].append(f"{name}/{corpus}: cannot load windows")
        if meta is not None:
            if meta.get("regime") != "legacy32":
                reasons["regime"].append(f"{name}: regime is not legacy32")
            if meta.get("ids_group") != IDS_GROUP:
                reasons["ids_group"].append(f"{name}: ids_group is not {IDS_GROUP}")
            ev = eager_value(meta)
            if ev is None:
                reasons["eager"].append(f"{name}: eager gate missing")
            elif not math.isfinite(ev) or ev < 0 or ev >= 1e-3:
                reasons["eager"].append(f"{name}: eager gate failed")

    # hardware identical and complete
    hws = {name: meta_hw(meta) for name, meta in metas.items()}
    if len(hws) == len(MODELS):
        for name, h in hws.items():
            if not h[0] or h[2] is None or h[3] is None or not h[1]:
                reasons["hardware"].append(f"{name}: incomplete hardware meta")
        if len(set(hws.values())) > 1:
            reasons["hardware"].append("different GPU/torch/transformers across models")

    # shape, KL falling, tokens
    for name in MODELS:
        for corpus in ("ntrex", "wmt24pp"):
            w = loaded.get((name, corpus), {})
            for lang in LANGS9:
                ww = w.get(lang)
                if not isinstance(ww, dict) or "fp" not in ww or not all(f"u{L}" in ww for L in LEVELS):
                    reasons["shape"].append(f"{name}/{corpus}/{lang}: missing language or scheme")
                    reasons["tokens"].append(f"{name}/{corpus}/{lang}: missing fp data")
                    reasons["kl_falling"].append(f"{name}/{corpus}/{lang}: missing scheme")
                    continue
                bad_shape = False
                for sch in ("fp", *(f"u{L}" for L in LEVELS)):
                    if sorted(ww[sch]) != list(range(32)):
                        reasons["shape"].append(f"{name}/{corpus}/{lang}: scheme is not 32 windows")
                        bad_shape = True
                        break
                sums = []
                for L in LEVELS:
                    vals = [v[1] for v in ww[f"u{L}"].values()]
                    s = sum(vals) if vals else float("nan")
                    if not math.isfinite(s):
                        reasons["kl_falling"].append(f"{name}/{corpus}/{lang}: non-finite KL")
                        sums = []
                        break
                    sums.append(s)
                if sums and not all(sums[i + 1] < sums[i] for i in range(len(sums) - 1)):
                    reasons["kl_falling"].append(f"{name}/{corpus}/{lang}: KL not falling with L")

    for corpus in ("ntrex", "wmt24pp"):
        ref = loaded.get(("qwen3-8b", corpus), {})
        for name in MODELS:
            w = loaded.get((name, corpus), {})
            for lang in LANGS9:
                if lang not in ref or lang not in w or "fp" not in ref[lang] or "fp" not in w[lang]:
                    continue
                rn = [v[0] for _, v in sorted(ref[lang]["fp"].items())]
                wn = [v[0] for _, v in sorted(w[lang]["fp"].items())]
                if rn != wn:
                    reasons["tokens"].append(f"tokens differ {name} vs base {corpus}/{lang}")

    # committed ids sha256 gate
    reasons["ids"].extend(check_ids(pathlib.Path(ids_root) if ids_root is not None else ROOT))

    # cross NLL gate on WMT24++ (total NLL over fp windows, same definition as bits_da21; no values printed)
    wde = loaded.get(("qwen3-8b-de", "wmt24pp"), {})
    wfr = loaded.get(("qwen3-8b-fr", "wmt24pp"), {})
    if all(l in wde and l in wfr and "fp" in wde.get(l, {}) and "fp" in wfr.get(l, {}) for l in ("deu", "fra")):
        def nll_total(w, lang):
            fp = w[lang]["fp"]
            vals = [v[2] for v in fp.values()]
            if not vals or sum(v[0] for v in fp.values()) <= 0:
                raise ValueError("missing/empty fp")
            return -sum(vals)
        try:
            if not nll_total(wde, "deu") < nll_total(wfr, "deu"):
                reasons["nll_gate"].append("NLL(DE,deu) is not lower than NLL(FR,deu)")
            if not nll_total(wfr, "fra") < nll_total(wde, "fra"):
                reasons["nll_gate"].append("NLL(FR,fra) is not lower than NLL(DE,fra)")
        except Exception:
            reasons["nll_gate"].append("cannot evaluate cross NLL gate")
    else:
        reasons["nll_gate"].append("missing WMT24++ data for cross NLL gate")

    _print(out, reasons)
    return 1 if any(reasons[g] for g in GATES) else 0


# ---------------------------------------------------------------- synthetic selftest
def _make_ids(root: pathlib.Path):
    g = {}
    for base, meta_p, prefix in (
        (root / "results/2026-12-22_bits/ids", root / "results/2026-12-22_bits/ids_meta.json", "ntrex"),
        (root / "results/2026-12-22_support/wmt24pp/ids", root / "results/2026-12-22_support/wmt24pp/ids_meta.json", "wmt24pp"),
    ):
        base.mkdir(parents=True, exist_ok=True)
        files = {}
        for lang in LANGS9:
            fn = f"{prefix}_{IDS_GROUP}_{lang}.ids"
            content = f"{prefix} {lang} ids\n1 2 3\n"
            (base / fn).write_text(content, encoding="utf-8")
            files[fn] = {"sha256": sha256_text(content)}
        meta_p.parent.mkdir(parents=True, exist_ok=True)
        meta_p.write_text(json.dumps({"groups": {IDS_GROUP: {"files": files}}}), encoding="utf-8")


def _write_windows(path: pathlib.Path, *, nll=None, token_shift=None, kl_break=None, compact=False):
    nll = nll or {}
    token_shift = token_shift or {}
    kl_break = kl_break or set()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        if compact:
            f.write("corpus,variant,lang,partner,scheme,window,n,kl,dh,ek,ev,top1,nfp,nq\n")
        else:
            f.write("corpus,lang,scheme,window,n,kl_sum,lp_fp_sum,p2_sum\n")
        for corpus in ("ntrex", "wmt24pp"):
            for lang in LANGS9:
                for wi in range(32):
                    nn = 200 + (wi % 3) + token_shift.get((corpus, lang), 0)
                    factor = nll.get((corpus, lang), 1.0)
                    lp = -2.0 * factor * nn
                    if compact:
                        nfp = -lp
                        f.write(f"{corpus},a,{lang},,fp,{wi},{nn},0,0,0,0,0,{nfp:.6f},1\n")
                    else:
                        f.write(f"{corpus},{lang},fp,{wi},{nn},0,{lp:.6f},{0.3*nn:.6f}\n")
                    for L in LEVELS:
                        k = math.exp(-2.0 * (math.log2(L) - 4.0))
                        sentinel = 987654.321 if (corpus, lang, L) in kl_break else 0.0
                        if compact:
                            f.write(f"{corpus},a,{lang},,u{L},{wi},{nn},{k*nn + sentinel:.6f},0,0,0,0,{nfp:.6f},1\n")
                        else:
                            f.write(f"{corpus},{lang},u{L},{wi},{nn},{k*nn + sentinel:.6f},{lp:.6f},{0.3*nn:.6f}\n")
                if compact:
                    # variant b must be ignored
                    f.write(f"{corpus},b,{lang},,u16,0,200,999999.0,0,0,0,0,400,1\n")


def _write_meta(d: pathlib.Path, *, regime="legacy32", eager=1e-5, ids_group=IDS_GROUP,
                gpu="NVIDIA L4", torch_v="2.8", tf_v="5.14.1", drop_eager=False, drop_hw=False):
    d.mkdir(parents=True, exist_ok=True)
    info = dict(gpus=[gpu], device="cuda", torch=torch_v, transformers=tf_v)
    if drop_hw:
        info.pop("gpus", None)
        info.pop("torch", None)
    payload = dict(regime=regime, split=False, gpu_name=gpu, info=info, model_dir=str(d / "model"))
    if not drop_eager:
        payload["eager_max_abs_dlp"] = eager
    payload["ids_group"] = ids_group
    (d / "meta.json").write_text(json.dumps(payload))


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

    with tempfile.TemporaryDirectory(prefix="da21_gates_") as td0:
        td = pathlib.Path(td0)
        ids_root = td / "ids_repo"
        _make_ids(ids_root)
        dirs = {m: td / "models" / m for m in MODELS}

        def write_all(compact=False, *, nll_override=None, token_shift=None, kl_break=None,
                      meta_override=None):
            for m in MODELS:
                nll = {}
                if m == "qwen3-8b-de":
                    nll[("wmt24pp", "deu")] = 0.9
                if m == "qwen3-8b-fr":
                    nll[("wmt24pp", "fra")] = 0.9
                if nll_override:
                    nll.update(nll_override.get(m, {}))
                _write_windows(dirs[m] / "windows.csv", nll=nll,
                               token_shift=(token_shift or {}).get(m, {}),
                               kl_break=set((kl_break or {}).get(m, [])), compact=compact)
                kw = dict(meta_override=meta_override or {})
                mo = (meta_override or {}).get(m, {})
                _write_meta(dirs[m], **mo)
        dmap = {m: str(dirs[m]) for m in MODELS}
        write_all()
        rc, out = run(dmap, ids_root)
        rec("synthetic_pass", rc == 0 and "RESULT: PASS" in out and all(f"PASS {g}" in out for g in GATES))
        rec("no_metric_numbers_printed", "987654" not in out and "ratio" not in out.lower()
            and "did" not in out.lower())

        write_all(compact=True)
        rc, out = run(dmap, ids_root)
        rec("compact_layout_pass", rc == 0 and "RESULT: PASS" in out)

        rc, out = run({m: dmap[m] for m in MODELS[:-1]}, ids_root)
        rec("missing_dir_caught", rc == 1 and "FAIL dirs" in out)

        write_all(meta_override={"qwen3-8b-fr": dict(regime="bf16")})
        rc, out = run(dmap, ids_root)
        rec("regime_caught", rc == 1 and "FAIL regime" in out)

        write_all(meta_override={"qwen3-8b-de": dict(ids_group="llama3")})
        rc, out = run(dmap, ids_root)
        rec("ids_group_caught", rc == 1 and "FAIL ids_group" in out)

        write_all(meta_override={"qwen3-8b": dict(eager=0.01)})
        rc, out = run(dmap, ids_root)
        rec("eager_fail_caught", rc == 1 and "FAIL eager" in out)

        write_all(meta_override={"qwen3-8b": dict(drop_eager=True)})
        rc, out = run(dmap, ids_root)
        rec("eager_missing_caught", rc == 1 and "FAIL eager" in out)

        write_all(meta_override={"qwen3-8b-de": dict(drop_hw=True)})
        rc, out = run(dmap, ids_root)
        rec("incomplete_hw_caught", rc == 1 and "FAIL hardware" in out)

        write_all(meta_override={"qwen3-8b-fr": dict(gpu="NVIDIA A100-SXM4-40GB")})
        rc, out = run(dmap, ids_root)
        rec("different_hw_caught", rc == 1 and "FAIL hardware" in out)

        # ids gate: missing file, sha mismatch
        write_all()
        p_ids = ids_root / "results/2026-12-22_bits/ids/ntrex_qwen_nobos_fra.ids"
        orig = p_ids.read_text(encoding="utf-8")
        p_ids.unlink()
        rc, out = run(dmap, ids_root)
        rec("ids_missing_file_caught", rc == 1 and "FAIL ids" in out)
        p_ids.write_text("tampered\n", encoding="utf-8")
        rc, out = run(dmap, ids_root)
        rec("ids_sha_mismatch_caught", rc == 1 and "FAIL ids" in out)
        p_ids.write_text(orig, encoding="utf-8")

        # shape: missing language, missing scheme
        for m in MODELS:
            _write_windows(dirs[m] / "windows.csv",
                           nll={("wmt24pp", "deu"): 0.9} if m == "qwen3-8b-de" else
                           ({("wmt24pp", "fra"): 0.9} if m == "qwen3-8b-fr" else {}))
        p = dirs["qwen3-8b-de"] / "windows.csv"
        lines = p.read_text().splitlines()
        p.write_text("\n".join([lines[0]] + [l for l in lines[1:] if not l.startswith("ntrex,ell,")]) + "\n")
        rc, out = run(dmap, ids_root)
        rec("missing_language_caught", rc == 1 and "FAIL shape" in out)

        write_all()
        p = dirs["qwen3-8b-fr"] / "windows.csv"
        lines = p.read_text().splitlines()
        p.write_text("\n".join([lines[0]] + [l for l in lines[1:] if not (l.startswith("ntrex,deu,u32,"))]) + "\n")
        rc, out = run(dmap, ids_root)
        rec("missing_scheme_caught", rc == 1 and "FAIL shape" in out)

        write_all()
        p = dirs["qwen3-8b"] / "windows.csv"
        lines = p.read_text().splitlines()
        outl = [lines[0]]
        for l in lines[1:]:
            parts = l.split(",")
            if len(parts) > 4 and parts[0] == "ntrex" and parts[1] == "eng" and parts[2] == "u16" and parts[3] == "0":
                continue
            outl.append(l)
        p.write_text("\n".join(outl) + "\n")
        rc, out = run(dmap, ids_root)
        rec("wrong_window_count_caught", rc == 1 and "FAIL shape" in out)

        write_all(kl_break={"qwen3-8b-de": [("ntrex", "pol", 64)]})
        rc, out = run(dmap, ids_root)
        rec("kl_falling_caught", rc == 1 and "FAIL kl_falling" in out and "987654" not in out)

        write_all(token_shift={"qwen3-8b-fr": {("ntrex", "pol"): 1}})
        rc, out = run(dmap, ids_root)
        rec("tokens_caught", rc == 1 and "FAIL tokens" in out)

        # cross NLL directions
        write_all(nll_override={"qwen3-8b-fr": {("wmt24pp", "deu"): 0.5}})
        rc, out = run(dmap, ids_root)
        rec("cross_nll_deu_caught", rc == 1 and "FAIL nll_gate" in out)
        write_all(nll_override={"qwen3-8b-de": {("wmt24pp", "fra"): 0.5}})
        rc, out = run(dmap, ids_root)
        rec("cross_nll_fra_caught", rc == 1 and "FAIL nll_gate" in out)

        # runs[*].eager format accepted
        for m in MODELS:
            p = dirs[m] / "meta.json"
            mm = json.loads(p.read_text())
            mm.pop("eager_max_abs_dlp", None)
            mm["runs"] = {f"{c}_{l}": dict(eager_max_abs_dlp=1e-5) for c in ("ntrex", "wmt24pp") for l in LANGS9}
            p.write_text(json.dumps(mm))
        write_all_restore = False
        # rewrite windows clean (meta remains runs format? write_all would overwrite; just rerun)
        for m in MODELS:
            _write_windows(dirs[m] / "windows.csv",
                           nll={("wmt24pp", "deu"): 0.9} if m == "qwen3-8b-de" else
                           ({("wmt24pp", "fra"): 0.9} if m == "qwen3-8b-fr" else {}))
        rc, out = run(dmap, ids_root)
        rec("runs_eager_format_pass", rc == 0 and "RESULT: PASS" in out)

    ok = all(c[1] for c in checks)
    print(f"selftest RESULT: {'PASS' if ok else 'FAIL'} ({sum(c[1] for c in checks)}/{len(checks)} checks)")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dirs", help="qwen3-8b=DIR,qwen3-8b-de=DIR,qwen3-8b-fr=DIR")
    ap.add_argument("--ids-root", default=None)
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
            ap.error("--dirs must be NAME=DIR pairs separated by commas")
        k, v = part.split("=", 1)
        dirs[k.strip()] = v.strip()
    return verify_gates(dirs, ids_root=a.ids_root)


if __name__ == "__main__":
    sys.exit(main())
