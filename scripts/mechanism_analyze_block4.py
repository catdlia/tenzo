#!/usr/bin/env python3
"""Block 4 analysis: rel/R over 8 languages; G5 verdict; descriptive position/length correlations."""
from __future__ import annotations

import argparse
import csv
import json
import math
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import mechanism_common as C  # noqa: E402

MODELS = ["qwen2.5-0.5b", "qwen2.5-1.5b", "qwen2.5-3b"]
LANGS = ["en", "de", "uk", "bg", "pl", "cs", "tr", "el"]
CFGS = [("q4_0", "f16"), ("q4_0", "q4_0"), ("q8_0", "q8_0")]
ARMS = ["A0", "A1", "A6"]


def ci(x):
    x = np.asarray(x)[np.isfinite(x)]
    return (float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))) if len(x) else (math.nan, math.nan)


def spearman(x, y):
    from scipy.stats import spearmanr  # may be absent; fallback below
    return spearmanr(x, y)


def rank(a):
    a = np.asarray(a, float)
    o = np.argsort(a, kind="mergesort")
    r = np.empty(len(a))
    sa = a[o]
    i = 0
    while i < len(a):
        j = i
        while j + 1 < len(a) and sa[j + 1] == sa[i]:
            j += 1
        r[o[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return r


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results/2026-12-22_mechanism")
    a = ap.parse_args()
    root = pathlib.Path(a.root)
    idx = np.random.default_rng(0).integers(0, 32, size=(10000, 32))
    rows, stats, metas = [], {}, {}
    for m in MODELS:
        d = root / "block4" / m
        if not d.exists():
            continue
        meta = json.loads((d / "meta.json").read_text()) if (d / "meta.json").exists() else {}
        metas[m] = meta
        for k, v in CFGS:
            arms = ["A0", "A1", "A6"] if (k, v) != ("q8_0", "q8_0") else ["A0", "A1"]
            for arm in arms:
                # per-language rel and paired bootstrap
                for lg in LANGS:
                    pb = d / f"ggml_f16_f16_{lg}.txt"
                    pa = d / f"mech_{k}_{v}_{arm}_on_{lg}.txt"
                    if not (pb.exists() and pa.exists()):
                        continue
                    b, aa = C.read_scores(pb), C.read_scores(pa)
                    if sorted(b) != list(range(32)) or sorted(aa) != list(range(32)):
                        continue
                    B = np.array([-b[w].sum() for w in range(32)])
                    A = np.array([-aa[w].sum() for w in range(32)])
                    D = A - B
                    rel = 100.0 * D.sum() / B.sum()
                    rb = 100.0 * D[idx].sum(1) / B[idx].sum(1)
                    lo, hi = ci(rb)
                    stats[(m, k, v, arm, lg)] = dict(B=B, A=A, rel=rel, rb=rb, lo=lo, hi=hi, b=b, aa=aa)
                    rows.append(dict(model=m, config=f"{k}/{v}", K=k, V=v, arm=arm, lang=lg, rel=rel, rel_lo=lo, rel_hi=hi,
                                     n_tokens=int(sum(len(b[w]) - 1 for w in range(32))), n_windows=32,
                                     n_ctx_A1=meta.get("n_ctx_A1", {}).get("per_lang", {}).get(lg) if isinstance(meta.get("n_ctx_A1"), dict) else None))
        # identity A6=A0 for q8_0/q8_0: copy rows with note
        if all((m, "q8_0", "q8_0", "A0", lg) in stats for lg in LANGS):
            for lg in LANGS:
                st = stats[(m, "q8_0", "q8_0", "A0", lg)]
                stats[(m, "q8_0", "q8_0", "A6", lg)] = st
                rows.append(dict(model=m, config="q8_0/q8_0", K="q8_0", V="q8_0", arm="A6", lang=lg, rel=st["rel"], rel_lo=st["lo"], rel_hi=st["hi"],
                                 n_tokens=int(sum(len(st["b"][w]) - 1 for w in range(32))), n_windows=32,
                                 n_ctx_A1=metas.get(m, {}).get("n_ctx_A1", {}).get("per_lang", {}).get(lg) if isinstance(metas.get(m, {}).get("n_ctx_A1"), dict) else None))
    # R = rel_lang - rel_en with paired bootstrap
    for m in MODELS:
        for k, v in CFGS:
            for arm in ARMS:
                if (m, k, v, arm, "en") not in stats:
                    continue
                en = stats[(m, k, v, arm, "en")]
                for lg in LANGS[1:]:
                    if (m, k, v, arm, lg) not in stats:
                        continue
                    st = stats[(m, k, v, arm, lg)]
                    R = st["rel"] - en["rel"]
                    Rb = st["rb"] - en["rb"]
                    rlo, rhi = ci(Rb)
                    st["R"] = R; st["R_lo"] = rlo; st["R_hi"] = rhi
                    for r in rows:
                        if (r["model"], r["K"], r["V"], r["arm"], r["lang"]) == (m, k, v, arm, lg):
                            r["R"] = R; r["R_lo"] = rlo; r["R_hi"] = rhi
    out = root / "block4/block4_scores.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        keys = ["model", "config", "K", "V", "arm", "lang", "rel", "rel_lo", "rel_hi", "R", "R_lo", "R_hi", "n_tokens", "n_windows", "n_ctx_A1"]
        with open(out, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
            w.writeheader(); w.writerows(rows)
    # G5
    g5_cells = {}
    q4_ok = {}
    for m in MODELS:
        d = root / "block4" / m
        meta = metas.get(m, {})
        cells = {}
        for lg in LANGS:
            st = stats.get((m, "q4_0", "f16", "A1", lg))
            en = stats.get((m, "q4_0", "f16", "A1", "en"))
            if st is None or en is None:
                continue
            R = st["rel"] - en["rel"]
            Rb = st["rb"] - en["rb"]
            rlo, rhi = ci(Rb)
            cells[lg] = dict(R=R, R_lo=rlo, R_hi=rhi, rel=st["rel"], rel_lo=st["lo"], rel_hi=st["hi"])
        if "uk" in cells:
            c = cells["uk"]
            q4_ok[m] = bool(max(c["R_hi"], -c["R_lo"]) < 0.5)
        else:
            q4_ok[m] = None
        g5_cells[m] = dict(q4_0_f16_A1=cells)
    el_st = stats.get(("qwen2.5-0.5b", "q8_0", "q8_0", "A1", "el"))
    el_ok = bool(el_st is not None and el_st["hi"] < 1.0)
    complete = all(q4_ok.get(m) is not None for m in MODELS) and el_st is not None
    if not complete:
        verdict = "not_evaluated"
    elif all(q4_ok[m] for m in MODELS) and el_ok:
        verdict = "confirmed"
    else:
        verdict = "refuted"
    g5 = dict(plan="results/2026-12-22_mechanism/PLAN.md", rule="G5: A1 on q4_0/f16: for each of 3 models max(R_UK_hi, -R_UK_lo) < 0.5 pp; and A1 on q8_0/q8_0 for Qwen2.5-0.5B: rel_EL_hi < 1%",
              q4_0_f16_A1_R_UK_ok=q4_ok, q8_0_q8_0_A1_qwen05_el=dict(rel=el_st["rel"] if el_st else None, lo=el_st["lo"] if el_st else None, hi=el_st["hi"] if el_st else None, ok=el_ok),
              cells=g5_cells, verdict=verdict)
    # descriptive; need per-token position/length analysis and q8 EL A0/A1 values
    pos = {}
    for m in MODELS:
        pos[m] = {}
        for k, v in CFGS:
            for arm in ("A0", "A1"):
                for lg in ("en", "uk", "el"):
                    st = stats.get((m, k, v, arm, lg))
                    if st is None:
                        continue
                    # per-token extra NLL vs relative position within each window
                    dx, dy, dx_abs = [], [], []
                    for w in range(32):
                        b, aa = st["b"][w], st["aa"][w]
                        d = (-aa) - (-b)
                        T = len(d)
                        posr = np.arange(T, dtype=float) / max(T - 1, 1)
                        dx.append(posr); dy.append(d); dx_abs.append(np.arange(T, dtype=float))
                    x = np.concatenate(dx); y = np.concatenate(dy); xa = np.concatenate(dx_abs)
                    def corr(a, b):
                        a = np.asarray(a, float); b = np.asarray(b, float)
                        if a.std() == 0 or b.std() == 0:
                            return None
                        return float(np.corrcoef(a, b)[0, 1])
                    pos[m][f"{k}/{v}:{arm}:{lg}"] = dict(
                        mean_extra_nll_first_half=float(y[x < 0.5].mean()) if (x < 0.5).any() else None,
                        mean_extra_nll_second_half=float(y[x >= 0.5].mean()) if (x >= 0.5).any() else None,
                        pearson_relpos=corr(x, y), pearson_abspos=corr(xa, y),
                        spearman_abs_pos_minus_mean_extra=None)
    # language rel vs length/fertility across 8 languages
    lang_corr = {}
    for m in MODELS:
        for k, v in CFGS:
            for arm in ("A0", "A1"):
                rels = [stats.get((m, k, v, arm, lg), {}).get("rel") for lg in LANGS]
                ntok = []
                for lg in LANGS:
                    st = stats.get((m, k, v, arm, lg))
                    ntok.append(float(sum(len(st["b"][w]) - 1 for w in range(32))) if st else None)
                if any(x is None for x in rels + ntok):
                    continue
                rx, ry = rank(rels), rank(ntok)
                rho = float(np.corrcoef(rx, ry)[0, 1]) if np.std(rx) > 0 and np.std(ry) > 0 else None
                lang_corr[f"{m}:{k}/{v}:{arm}"] = dict(spearman_rel_vs_tokens=rho, rel=dict(zip(LANGS, rels)),
                                                       n_tokens=dict(zip(LANGS, ntok)))
    # q8_0/q8_0 EL descriptive for 0.5B and other models
    el_q8 = {}
    for m in MODELS:
        for arm in ("A0", "A1"):
            st = stats.get((m, "q8_0", "q8_0", arm, "el"))
            if st:
                el_q8[f"{m}:{arm}"] = dict(rel=st["rel"], lo=st["lo"], hi=st["hi"])
    outj = dict(plan="results/2026-12-22_mechanism/PLAN.md", G5=g5, q8_0_q8_0_EL=el_q8,
                descriptive_position=pos, descriptive_language_length=lang_corr,
                note="position/length correlations are descriptive; tokens within/across windows are not independent; 8 languages only.")
    (root / "block4/verdict_G5.json").write_text(json.dumps(outj, indent=1, default=lambda o: None) + "\n")
    print("G5", verdict, "q4_ok", q4_ok, "el_ok", el_ok, "el_q8", el_q8)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
