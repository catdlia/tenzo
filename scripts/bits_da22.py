#!/usr/bin/env python3
"""D-A22 part B: top-1 accuracy of the compressed KV cache on all NTREX and WMT24++ windows.

Rule: PLAN.md (claude/2026-12-22-bits @ 7fe68dc5), three D-A22 records (02.01 02:25, 02.29, 02:33,
amendments 1-9 take precedence).

Subcommands:
  verdict   gate the first 32 windows against the committed CSVs, then bootstrap documents (10 000,
            seed 0) and write B_VERDICT.json, tables and B_REPORT.md
  selftest  synthetic checks of the gate, the document bootstrap and every verdict branch

Only the shell is written here; no numbers are produced without measurements.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import pathlib
import subprocess
import sys
import tempfile

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
D22 = ROOT / "results/2026-12-25_ds/da22"
META_DEFAULT = D22 / "ids_meta.json"
B, SEED = 10000, 0
OLD_N = 32
CORPORA = ("ntrex", "wmt24pp")
# tag, model a taught x, model b taught y, placebo languages (PLAN amendment 4)
PAIRS = [
    dict(tag="4B", a="mamaylm-4b", x="ukr", b="bggpt-4b", y="bul", placebo=("ell", "tur", "pol")),
    dict(tag="9B", a="mamaylm-9b", x="ukr", b="bggpt-9b", y="bul", placebo=("deu", "ell", "pol")),
    dict(tag="Mistral-7B", a="bielik-7b", x="pol", b="leolm-7b", y="deu", placebo=("tur", "ukr", "ces")),
    dict(tag="Llama-2-7B", a="qra-7b", x="pol", b="leolm-llama2-7b", y="deu", placebo=("ces", "ell", "ukr")),
]
GROUP = {"mamaylm-4b": "gemma3", "bggpt-4b": "gemma3", "mamaylm-9b": "gemma2", "bggpt-9b": "gemma2",
         "bielik-7b": "mistral", "leolm-7b": "mistral", "qra-7b": "llama2", "leolm-llama2-7b": "llama2"}
MODELS = [m for p in PAIRS for m in (p["a"], p["b"])]
SCHEMES = ("fp", "u16", "u8")
OLD_CANDIDATES = [ROOT / "results/2026-12-22_support/data", ROOT / "results/2026-12-22_bits/data"]


def ci(arr):
    arr = np.asarray(arr, float)
    good = arr[1:][np.isfinite(arr[1:])]
    if not len(good):
        return dict(point=float(arr[0]), lo=float("nan"), hi=float("nan"))
    return dict(point=float(arr[0]), lo=float(np.percentile(good, 2.5)), hi=float(np.percentile(good, 97.5)))


def write_csv(path: pathlib.Path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


# ---------------------------------------------------------------- load and gate
def load_meta(path=META_DEFAULT):
    return json.loads(pathlib.Path(path).read_text(encoding="utf-8"))


def load_run(d: pathlib.Path, corpus: str, lang: str):
    """Return {scheme: {field: np.ndarray}} over windows, from the per-corpus CSV of bits_measure.py."""
    p = d / f"{corpus}_full_{lang}.csv"
    if not p.exists():
        raise FileNotFoundError(str(p))
    rows = list(csv.DictReader(open(p, encoding="utf-8")))
    out = {}
    fields = ("n", "lp_fp_sum", "kl_sum", "top1_changes", "correct_fp", "correct_q", "correct_to_incorrect", "incorrect_to_correct")
    for sch in SCHEMES:
        rs = [r for r in rows if r["scheme"] == sch]
        if not rs:
            raise ValueError(f"scheme {sch} missing in {p}")
        rs.sort(key=lambda r: int(r["window"]))
        out[sch] = {f: np.array([float(r[f]) for r in rs], float) for f in fields}
        out[sch]["window"] = np.array([int(r["window"]) for r in rs], int)
        if list(out[sch]["window"]) != list(range(len(rs))):
            raise ValueError(f"window numbering is not 0..N-1 in {p} {sch}")
    return out


def read_old_csv(model: str, corpus: str, lang: str, old_root=None, old_ref="origin/claude/2026-12-22-bits"):
    """Rows of the old 32-window windows.csv for one model; local tree first, then git show from the branch."""
    rel = f"results/2026-12-22_support/data/{model}.legacy32/windows.csv"
    if old_root:
        p = pathlib.Path(old_root) / f"{model}.legacy32/windows.csv"
        if p.exists():
            return list(csv.DictReader(open(p, encoding="utf-8")))
    for base in OLD_CANDIDATES:
        p = base / f"{model}.legacy32/windows.csv"
        if p.exists():
            return list(csv.DictReader(open(p, encoding="utf-8")))
    try:
        b = subprocess.run(["git", "-C", str(ROOT), "show", f"{old_ref}:{rel}"], check=True, capture_output=True).stdout
        return list(csv.DictReader(io.StringIO(b.decode("utf-8"))))
    except Exception as e:
        raise FileNotFoundError(f"old CSV for {model}: {rel} ({e})")


def gate_old32(loaded, meta, old_root=None, old_ref="origin/claude/2026-12-22-bits"):
    """Compare the first 32 windows of the new measurement with the committed old windows.csv.
    Gate (PLAN 02.01 03:10): tokens n equal on every window; sum log p without compression
    (lp_fp_sum vs -nfp) relative difference <= 1e-3 on every window; KL per cell
    (model, language, corpus, level; sum over 32 windows) |0.5*log2(new/old)| <= 0.137 bits.
    Per-window KL and flip are written to the CSV without a threshold. Historical cells that
    are absent from the old CSV (Llama-2 WMT24++ placebo languages) are reported as missing."""
    rows, bad, missing, cell_rows = [], [], [], []
    for corpus in CORPORA:
        old_cache = {}
        for p in PAIRS:
            for model, langs in ((p["a"], (p["x"], p["y"], *p["placebo"])), (p["b"], (p["x"], p["y"], *p["placebo"]))):
                if model not in old_cache:
                    old_cache[model] = {}
                    for lang in set(langs):
                        rr = read_old_csv(model, corpus, lang, old_root, old_ref)
                        old_cache[model][lang] = [r for r in rr if r.get("corpus", "ntrex") in (corpus, corpus + "_full")
                                                  and r.get("variant", "a") == "a" and not r.get("partner")
                                                  and r["lang"] == lang and r["scheme"] in ("fp", "u8", "u16")
                                                  and int(r["window"]) < OLD_N]
                for lang in langs:
                    new = loaded[model, corpus, lang]
                    old_rows = old_cache[model][lang]
                    by_sch = {}
                    for r in old_rows:
                        by_sch.setdefault(r["scheme"], {})[int(r["window"])] = r
                    fp_rows = by_sch.get("fp", {})
                    for sch in ("u16", "u8"):
                        o = by_sch.get(sch, {})
                        new_ks, old_ks, n_old_windows = 0.0, 0.0, 0
                        for wi in range(OLD_N):
                            r = o.get(wi)
                            r_fp = fp_rows.get(wi) or r
                            if r is None or r_fp is None:
                                missing.append(dict(model=model, corpus=corpus, lang=lang, scheme=sch, window=wi))
                                continue
                            nn = float(new[sch]["n"][wi])
                            old_n = float(r["n"])
                            ok_n = nn == old_n
                            new_lp = float(new[sch]["lp_fp_sum"][wi])
                            old_lp = -float(r_fp["nfp"])
                            rel_lp = abs(new_lp - old_lp) / max(abs(old_lp), 1e-30)
                            ok_lp = rel_lp <= 1e-3
                            new_kl, old_kl = float(new[sch]["kl_sum"][wi]), float(r["kl"])
                            new_flip, old_flip = float(new[sch]["top1_changes"][wi]), float(r["top1"])
                            new_ks += new_kl
                            old_ks += old_kl
                            n_old_windows += 1
                            ok = bool(ok_n and ok_lp)
                            rows.append(dict(model=model, corpus=corpus, lang=lang, scheme=sch, window=wi,
                                             n_new=nn, n_old=old_n, lp_fp_new=new_lp, lp_fp_old=old_lp, lp_fp_rel=rel_lp,
                                             kl_new=new_kl, kl_old=old_kl, flip_new=new_flip, flip_old=old_flip,
                                             ok_n=int(ok_n), ok_lp_fp=int(ok_lp), ok=int(ok)))
                            if not ok:
                                bad.append(dict(model=model, corpus=corpus, lang=lang, scheme=sch, window=wi,
                                                metric=("n" if not ok_n else "") + ("lp_fp" if not ok_lp else ""),
                                                n=(nn, old_n), lp_fp=(new_lp, old_lp), rel=rel_lp, ok=False))
                        if n_old_windows == OLD_N:
                            half = (0.5 * math.log2(new_ks / old_ks)) if old_ks > 0 and new_ks > 0 else float("nan")
                            ok_cell = bool(math.isfinite(half) and abs(half) <= 0.137)
                            cell_rows.append(dict(model=model, corpus=corpus, lang=lang, scheme=sch,
                                                  kl_new_sum=new_ks, kl_old_sum=old_ks,
                                                  half_log2_new_over_old=half, n_windows=n_old_windows, ok=int(ok_cell)))
                            if not ok_cell:
                                bad.append(dict(model=model, corpus=corpus, lang=lang, scheme=sch, window="cell",
                                                metric="cell_kl", kl_sum=(new_ks, old_ks), half_log2=half, ok=False))
    return rows, bad, missing, cell_rows

def gate_measurements(root: pathlib.Path, meta, old_root=None, old_ref="origin/claude/2026-12-22-bits"):
    """Load all model outputs and check the structural gates."""
    reasons, loaded, metas = [], {}, {}
    for p in PAIRS:
        pair_hw = {}
        for model in (p["a"], p["b"]):
            d = root / f"{model}.legacy32"
            mp = d / "meta.json"
            if not mp.exists():
                reasons.append(f"missing meta {mp}")
                continue
            try:
                m = json.loads(mp.read_text(encoding="utf-8"))
            except Exception as e:
                reasons.append(f"bad meta {mp}: {e}")
                continue
            metas[model] = m
            if m.get("model") not in (None, model):
                reasons.append(f"{model}: meta model mismatch {m.get('model')}")
            if m.get("regime") not in (None, "legacy32") and m.get("args", {}).get("regime") not in (None, "legacy32"):
                reasons.append(f"{model}: regime != legacy32")
            if m.get("ids_group") not in (None, GROUP[model]):
                reasons.append(f"{model}: ids_group {m.get('ids_group')} != {GROUP[model]}")
            eager = [v.get("eager_max_abs_dlp") for v in m.get("runs", {}).values() if v.get("eager_max_abs_dlp") is not None]
            if eager and max(eager) >= 1e-3:
                reasons.append(f"{model}: eager gate {max(eager)}")
            hw = (tuple(m.get("info", {}).get("gpus", [])) if m.get("info") else None)
            if hw is None or not hw:
                hw = tuple(m.get("gpu_names", []))
            pair_hw[model] = hw
            for corpus in CORPORA:
                for lang in (p["x"], p["y"], *p["placebo"]):
                    try:
                        loaded[model, corpus, lang] = load_run(d, corpus, lang)
                    except Exception as e:
                        reasons.append(f"{model}/{corpus}/{lang}: {e}")
        if len(set(map(str, pair_hw.values()))) > 1:
            reasons.append(f"pair {p['tag']}: different hardware {pair_hw}")
    if reasons:
        return dict(passed=False, reasons=sorted(set(reasons))), loaded, metas, [], [], []
    # window counts and identical token counts in the two siblings (same tokenizer group and ids)
    for corpus in CORPORA:
        nw = meta["ntrex" if corpus == "ntrex" else "wmt24pp"]["n_windows"]
        for p in PAIRS:
            for lang in (p["x"], p["y"], *p["placebo"]):
                a = loaded[p["a"], corpus, lang]["fp"]["n"]
                b = loaded[p["b"], corpus, lang]["fp"]["n"]
                if len(a) != nw or len(b) != nw:
                    reasons.append(f"{corpus}/{lang}: {len(a)}/{len(b)} windows, expected {nw}")
                elif not np.array_equal(a, b):
                    reasons.append(f"pair {p['tag']} {corpus}/{lang}: tokens differ between siblings")
                for sch in ("u16", "u8"):
                    for model in (p["a"], p["b"]):
                        d = loaded[model, corpus, lang][sch]
                        if not np.isfinite(d["kl_sum"]).all() or (d["kl_sum"] < 0).any():
                            reasons.append(f"{model} {corpus}/{lang} {sch}: bad KL")
                        if not (d["correct_fp"] <= d["n"]).all() or not (d["correct_q"] <= d["n"]).all():
                            reasons.append(f"{model} {corpus}/{lang} {sch}: correctness > n")
    if reasons:
        return dict(passed=False, reasons=sorted(set(reasons))), loaded, metas, [], [], []
    rows, bad, missing, cell_rows = gate_old32(loaded, meta, old_root, old_ref)
    gate = dict(passed=len(bad) == 0, reasons=[f"old32 mismatch: {b}" for b in bad[:20]], n_discrepancies=len(bad),
                n_compared=len(rows), n_cells_compared=len(cell_rows), n_missing_old=len(missing))
    return gate, loaded, metas, rows, bad, cell_rows


# ---------------------------------------------------------------- model of pair effects
def cluster_weights(meta, corpus, subset):
    """Doc-level cluster weights C [B+1, D]; row 0 is the full sample. subset: 'new' or 'old32'."""
    key = "ntrex" if corpus == "ntrex" else "wmt24pp"
    wins = meta[key]["windows"]
    if subset == "new":
        sel = [i for i, w in enumerate(wins) if not w.get("old", i < OLD_N)]
    else:
        sel = [i for i, w in enumerate(wins) if w.get("old", i < OLD_N)]
    docs = []
    cluster = {}
    for wi in sel:
        d = wins[wi].get("document")
        if d not in cluster:
            cluster[d] = len(docs)
            docs.append(d)
    idx = np.array([cluster[wins[wi].get("document")] for wi in sel], int)
    return sel, idx, len(docs)


def cluster_sums(arr, windows, cluster_idx, n_docs):
    """Sum per-window array over windows, grouped by document cluster."""
    out = np.zeros((n_docs,) + np.asarray(arr).shape[1:], dtype=float)
    vals = np.asarray(arr, float)[windows]
    for wi_pos, c in enumerate(cluster_idx):
        out[c] += vals[wi_pos]
    return out


def doc_draws(n_docs, b=B, seed=SEED):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_docs, (b, n_docs))
    C = np.zeros((b + 1, n_docs), float)
    C[0] = 1.0
    np.add.at(C, (np.repeat(np.arange(1, b + 1), n_docs), idx.ravel()), 1.0)
    return C


def bootstrap_counts(loaded, meta, corpus, subset, b=B, seed=SEED):
    """Per-draw token and correct counts (needed for pooling the two corpora), plus point cells."""
    windows, cidx, D = cluster_weights(meta, corpus, subset)
    C = doc_draws(D, b, seed)
    counts, cells = {}, {}
    for model in MODELS:
        p = next(p for p in PAIRS if model in (p["a"], p["b"]))
        langs = (p["x"], p["y"], *p["placebo"])
        for lang in langs:
            for sch in SCHEMES:
                d = loaded[model, corpus, lang][sch]
                fields = ("n", "correct_fp", "correct_q", "top1_changes", "kl_sum")
                S = {f: cluster_sums(d[f], windows, cidx, D) for f in fields}
                counts[model, lang, sch] = dict(
                    n=C @ S["n"], correct_fp=C @ S["correct_fp"], correct_q=C @ S["correct_q"],
                    top1=C @ S["top1_changes"], kl=C @ S["kl_sum"],
                    n_total=float(d["n"][windows].sum()),
                    correct_fp_total=float(d["correct_fp"][windows].sum()),
                    correct_q_total=float(d["correct_q"][windows].sum()),
                    top1_total=float(d["top1_changes"][windows].sum()),
                    c2w_total=float(d["correct_to_incorrect"][windows].sum()),
                    w2c_total=float(d["incorrect_to_correct"][windows].sum()))
                N = counts[model, lang, sch]["n"]
                acc_fp = counts[model, lang, sch]["correct_fp"] / N
                acc_q = counts[model, lang, sch]["correct_q"] / N
                cells[model, lang, sch] = dict(n=counts[model, lang, sch]["n_total"],
                                               acc_fp=float(acc_fp[0]), acc_q=float(acc_q[0]),
                                               loss_pp=float(100 * (acc_fp[0] - acc_q[0])),
                                               flip_pct=float(100 * counts[model, lang, sch]["top1_total"] / counts[model, lang, sch]["n_total"]),
                                               kl=float(counts[model, lang, sch]["kl"][0] / N[0]),
                                               c2w=float(d["correct_to_incorrect"][windows].sum()),
                                               w2c=float(d["incorrect_to_correct"][windows].sum()))
    return counts, cells, C, windows, D


def bootstrap_corpus(loaded, meta, corpus, subset, b=B, seed=SEED):
    """Return all per-model/language/scheme bootstrap arrays (draws [B+1]) and point cells."""
    counts, cells, C, windows, D = bootstrap_counts(loaded, meta, corpus, subset, b, seed)
    boot = {}
    for key, x in counts.items():
        N = x["n"]
        acc_fp = x["correct_fp"] / N
        acc_q = x["correct_q"] / N
        boot[key] = dict(acc_fp=acc_fp, acc_q=acc_q, loss=100 * (acc_fp - acc_q),
                         flip=100 * x["top1"] / N, kl=x["kl"] / N,
                         n=x["n_total"], correct_fp=x["correct_fp_total"],
                         correct_q=x["correct_q_total"], top1=x["top1_total"])
    return boot, cells, C, windows, D

def pair_effect(boot, p, sch):
    """Draws of effect, brother loss, own loss, effect - quarter of brother loss and per-language effects."""
    a, b, x, y = p["a"], p["b"], p["x"], p["y"]
    Lax, Lay = boot[a, x, sch]["loss"], boot[a, y, sch]["loss"]
    Lbx, Lby = boot[b, x, sch]["loss"], boot[b, y, sch]["loss"]
    ex = Lbx - Lax
    ey = Lay - Lby
    eff = 0.5 * (ex + ey)
    brother = 0.5 * (Lbx + Lay)
    own = 0.5 * (Lax + Lby)
    eminus = eff - 0.25 * brother
    flip_ax, flip_ay = boot[a, x, sch]["flip"], boot[a, y, sch]["flip"]
    flip_bx, flip_by = boot[b, x, sch]["flip"], boot[b, y, sch]["flip"]
    fl_ex = flip_bx - flip_ax
    fl_ey = flip_ay - flip_by
    fl_mean = 0.5 * (fl_ex + fl_ey)
    return dict(lang_x=ci(ex), lang_y=ci(ey), effect=ci(eff), brother_loss=ci(brother), own_loss=ci(own),
                effect_minus_quarter_brother=ci(eminus), flip_effect=ci(fl_mean),
                flip_lang_x=ci(fl_ex), flip_lang_y=ci(fl_ey),
                draws=dict(effect=eff, brother=brother, own=own, eminus=eminus,
                           lang_x=ex, lang_y=ey, flip_effect=fl_mean))


def placebo_effect(boot, p, sch):
    U = p["placebo"]
    a, b = p["a"], p["b"]
    out = {}
    for i in range(len(U)):
        for j in range(i + 1, len(U)):
            u, v = U[i], U[j]
            # same formula as the taught effect for a hypothetical pair (u, v):
            # 0.5 * [(L_b(u) - L_a(u)) + (L_a(v) - L_b(v))]
            arr = 0.5 * ((boot[b, u, sch]["loss"] - boot[a, u, sch]["loss"]) +
                         (boot[a, v, sch]["loss"] - boot[b, v, sch]["loss"]))
            out[f"{u}-{v}"] = ci(arr)
    best = max(out, key=lambda k: abs(out[k]["point"]))
    return dict(max_pair=best, max=out[best], pairs=out)


def without_mistral(pair_draws):
    sel = [d for tag, d in pair_draws.items() if tag != "Mistral-7B"]
    return np.mean(sel, axis=0)


def verdict_rule(eff, without, brother, eminus, require_without=True):
    """PLAN 03:11 order of branches, first matching wins:
    lower bound of effect > 0 -> repeated (in B also lower bound without Mistral-7B > 0; otherwise
    'лише за рахунок найсильнішої пари'); upper bound < 0 -> opposite; brother loss lower > 0
    and upper bound of (effect - quarter brother loss) < 0 -> not repeated; otherwise not established."""
    if eff["lo"] > 0:
        if require_without and (without is None or not (without["lo"] > 0)):
            return "лише за рахунок найсильнішої пари"
        return "повторено"
    if eff["hi"] < 0:
        return "протилежне"
    if brother["lo"] > 0 and eminus["hi"] < 0:
        return "не повторено"
    return "не встановлено"


def verdict_note(label, eminus):
    """Mandatory note when the repeated branch matched and the effect is below a quarter of brother loss."""
    if label in ("повторено", "лише за рахунок найсильнішої пари") and eminus is not None and eminus["hi"] < 0:
        return "ефект менший за чверть втрати брата"
    return ""

def analyze_corpus(loaded, meta, corpus, b=B, seed=SEED):
    out = {"corpora": {}, "tables": {}}
    for subset in ("new", "old32"):
        boot, cells, C, windows, D = bootstrap_corpus(loaded, meta, corpus, subset, b, seed)
        res = {"subset": subset, "windows": len(windows), "documents": D, "bits": {}}
        for sch, bits in (("u8", 3), ("u16", 4)):
            pairs = {p["tag"]: pair_effect(boot, p, sch) for p in PAIRS}
            for tag, pe in pairs.items():
                pe["repeated_less_quarter"] = bool(pe["effect"]["lo"] > 0 and pe["effect_minus_quarter_brother"]["hi"] < 0)
            effs = np.stack([pairs[p["tag"]]["draws"]["effect"] for p in PAIRS], 0)
            mean4 = ci(effs.mean(0))
            no_m = ci(without_mistral({p["tag"]: pairs[p["tag"]]["draws"]["effect"] for p in PAIRS}))
            # verdict uses the mean of the four pairs for the brother-loss/disproof branch
            brother_mean = ci(np.mean([pairs[p["tag"]]["draws"]["brother"] for p in PAIRS], 0))
            own_mean = ci(np.mean([pairs[p["tag"]]["draws"]["own"] for p in PAIRS], 0))
            eminus_mean = ci(np.mean([pairs[p["tag"]]["draws"]["eminus"] for p in PAIRS], 0))
            placebos = {p["tag"]: placebo_effect(boot, p, sch) for p in PAIRS}
            v = verdict_rule(mean4, no_m, brother_mean, eminus_mean) if bits == 3 else None
            res["bits"][bits] = dict(
                scheme=sch, pairs=pairs, mean=pair_effect_from_mean(effs),
                mean4=mean4, mean4_without_mistral=no_m,
                brother_loss=brother_mean, own_loss=own_mean,
                effect_minus_quarter_brother=eminus_mean,
                verdict=v, verdict_note=verdict_note(v, eminus_mean) if v else "", placebo=placebos)
        res["cells"] = {f"{m}|{l}|{s}": v for (m, l, s), v in cells.items()}
        out["corpora"][subset] = res
    return out


def pair_effect_from_mean(effs):
    return dict(effect=ci(effs.mean(0)),
                by_pair={p["tag"]: ci(effs[i]) for i, p in enumerate(PAIRS)})


def analyze_combined(loaded, meta, b=B, seed=SEED):
    """Pooled new NTREX + WMT24++ windows, documents resampled separately in each corpus, tokens summed.
    Descriptive only: no verdict (PLAN 03:11, ds_core_74 item 2)."""
    cN, _, _, winN, DN = bootstrap_counts(loaded, meta, "ntrex", "new", b, seed)
    cW, _, _, winW, DW = bootstrap_counts(loaded, meta, "wmt24pp", "new", b, seed)
    boot = {}
    for key in cN:
        a, c = cN[key], cW[key]
        N = a["n"] + c["n"]
        cf = a["correct_fp"] + c["correct_fp"]
        cq = a["correct_q"] + c["correct_q"]
        acc_fp, acc_q = cf / N, cq / N
        boot[key] = dict(acc_fp=acc_fp, acc_q=acc_q, loss=100 * (acc_fp - acc_q),
                         flip=100 * (a["top1"] + c["top1"]) / N,
                         kl=(a["kl"] + c["kl"]) / N,
                         n=a["n_total"] + c["n_total"],
                         correct_fp=a["correct_fp_total"] + c["correct_fp_total"],
                         correct_q=a["correct_q_total"] + c["correct_q_total"],
                         top1=a["top1_total"] + c["top1_total"])
    cells = {}
    for key in cN:
        a, c = cN[key], cW[key]
        x = boot[key]
        m, l, sch = key
        cells[f"{m}|{l}|{sch}"] = dict(n=x["n"], acc_fp=float(x["acc_fp"][0]), acc_q=float(x["acc_q"][0]),
                                       loss_pp=float(x["loss"][0]), flip_pct=float(x["flip"][0]),
                                       kl=float(x["kl"][0]),
                                       c2w=float(a["c2w_total"] + c["c2w_total"]),
                                       w2c=float(a["w2c_total"] + c["w2c_total"]))
    out = {"subset": "combined_new", "windows": len(winN) + len(winW), "documents": DN + DW,
           "bits": {}, "cells": cells}
    for sch, bits in (("u8", 3), ("u16", 4)):
        pairs = {p["tag"]: pair_effect(boot, p, sch) for p in PAIRS}
        effs = np.stack([pairs[p["tag"]]["draws"]["effect"] for p in PAIRS], 0)
        mean4 = ci(effs.mean(0))
        no_m = ci(without_mistral({p["tag"]: pairs[p["tag"]]["draws"]["effect"] for p in PAIRS}))
        brother_mean = ci(np.mean([pairs[p["tag"]]["draws"]["brother"] for p in PAIRS], 0))
        own_mean = ci(np.mean([pairs[p["tag"]]["draws"]["own"] for p in PAIRS], 0))
        eminus_mean = ci(np.mean([pairs[p["tag"]]["draws"]["eminus"] for p in PAIRS], 0))
        out["bits"][bits] = dict(
            scheme=sch, pairs=pairs, mean=pair_effect_from_mean(effs),
            mean4=mean4, mean4_without_mistral=no_m, brother_loss=brother_mean,
            own_loss=own_mean, effect_minus_quarter_brother=eminus_mean,
            verdict=None, verdict_note="", placebo={p["tag"]: placebo_effect(boot, p, sch) for p in PAIRS})
    return out


def build_tables(meta, loaded, all_res, combined=None):
    cells_rows, eff_rows, place_rows = [], [], []
    def add_bits(corpus, subset, bits, br, verdict):
        for p in PAIRS:
            r = br["pairs"][p["tag"]]
            for name in ("lang_x", "lang_y", "effect", "brother_loss", "own_loss", "effect_minus_quarter_brother", "flip_effect"):
                q = r[name]
                eff_rows.append([corpus, subset, bits, p["tag"], name, f"{q['point']:.5f}", f"{q['lo']:.5f}", f"{q['hi']:.5f}", verdict])
            pl = br["placebo"][p["tag"]]
            place_rows.append([corpus, subset, bits, p["tag"], pl["max_pair"], f"{pl['max']['point']:.5f}", f"{pl['max']['lo']:.5f}", f"{pl['max']['hi']:.5f}",
                               f"{pl['pairs'][pl['max_pair']]['point']:.5f}"])
        q = br["mean4"]
        eff_rows.append([corpus, subset, bits, "mean4", "effect", f"{q['point']:.5f}", f"{q['lo']:.5f}", f"{q['hi']:.5f}", verdict])
        q = br["mean4_without_mistral"]
        eff_rows.append([corpus, subset, bits, "mean4_without_mistral", "effect", f"{q['point']:.5f}", f"{q['lo']:.5f}", f"{q['hi']:.5f}", verdict])
        for name in ("brother_loss", "own_loss", "effect_minus_quarter_brother"):
            q = br[name]
            eff_rows.append([corpus, subset, bits, "mean4", name, f"{q['point']:.5f}", f"{q['lo']:.5f}", f"{q['hi']:.5f}", verdict])
    for corpus, tres in all_res.items():
        for subset, res in tres["corpora"].items():
            for key, c in res["cells"].items():
                m, l, s = key.split("|")
                cells_rows.append([corpus, subset, m, GROUP[m], l, s, int(c["n"]), f"{c['acc_fp']:.6f}", f"{c['acc_q']:.6f}",
                                   f"{c['loss_pp']:.4f}", f"{c['flip_pct']:.5f}", f"{c['kl']:.8g}", int(c["c2w"]), int(c["w2c"])])
            for bits, br in res["bits"].items():
                add_bits(corpus, subset, bits, br, br["verdict"] or "")
    if combined is not None:
        for key, c in combined.get("cells", {}).items():
            m, l, s = key.split("|")
            cells_rows.append(["ntrex+wmt24pp", "new", m, GROUP[m], l, s, int(c["n"]), f"{c['acc_fp']:.6f}", f"{c['acc_q']:.6f}",
                               f"{c['loss_pp']:.4f}", f"{c['flip_pct']:.5f}", f"{c['kl']:.8g}", int(c["c2w"]), int(c["w2c"])])
        for bits, br in combined["bits"].items():
            add_bits("ntrex+wmt24pp", "new", bits, br, "без вердикту")
    return cells_rows, eff_rows, place_rows

def render_report(meta, gate, all_res, combined=None):
    lines = ["# D-A22 part B: next-token accuracy on full NTREX and WMT24++", ""]
    lines += [f"- Windows: NTREX {meta['ntrex']['n_windows']} (32 old, {meta['ntrex']['n_new']} new), "
              f"WMT24++ {meta['wmt24pp']['n_windows']} (32 old, {meta['wmt24pp']['n_new']} new).",
              "- Verdict is on 3 bits (u8), new NTREX windows only; document bootstrap 10 000, seed 0.",
              "- Effect = mean over two taught languages of [loss in sibling - loss in own model]; loss = accuracy(fp) - accuracy(compressed), percentage points.",
              f"- Old-32 gate: {'PASS' if gate['passed'] else 'FAIL'}; discrepancies: {gate.get('n_discrepancies', 0)}; "
              f"cells compared: {gate.get('n_cells_compared', 0)}, missing old cells: {gate.get('n_missing_old', 0)}.", ""]
    def write_bits(stack, subset_label, r):
        lines.append(f"### {subset_label} ({r['windows']} windows, {r['documents']} documents)")
        for bits in (3, 4):
            b = r["bits"][bits]
            lines.append(f"- {bits} bits ({b['scheme']}): mean4 {b['mean4']['point']:+.3f} "
                         f"[{b['mean4']['lo']:+.3f}, {b['mean4']['hi']:+.3f}], without Mistral "
                         f"{b['mean4_without_mistral']['point']:+.3f} [{b['mean4_without_mistral']['lo']:+.3f}, {b['mean4_without_mistral']['hi']:+.3f}], "
                         f"verdict: {b['verdict'] or 'без вердикту'}"
                         + (f"; {b['verdict_note']}" if b.get('verdict_note') else ""))
            for p in PAIRS:
                q = b["pairs"][p["tag"]]["effect"]
                pl = b["placebo"][p["tag"]]
                lines.append(f"  - {p['tag']}: {q['point']:+.3f} [{q['lo']:+.3f}, {q['hi']:+.3f}] "
                             f"(lang {p['x']} {b['pairs'][p['tag']]['lang_x']['point']:+.3f}, {p['y']} {b['pairs'][p['tag']]['lang_y']['point']:+.3f}); "
                             f"placebo {pl['max_pair']} {pl['max']['point']:+.3f} [{pl['max']['lo']:+.3f}, {pl['max']['hi']:+.3f}]; "
                             f"flip effect {b['pairs'][p['tag']]['flip_effect']['point']:+.3f} pp"
                             + ("; ефект менший за чверть втрати брата" if b['pairs'][p['tag']].get("repeated_less_quarter") else ""))
                if bits == 3 and subset_label == "new" and abs(pl["max"]["point"]) >= abs(q["point"]):
                    lines.append("    - у цій парі різниця не більша, ніж між невченими мовами, тому навчанню її приписати не можна.")
    for corpus, tres in all_res.items():
        lines.append(f"## {corpus}")
        for subset in ("new", "old32"):
            write_bits(tres["corpora"][subset], subset, tres["corpora"][subset])
            lines.append("")
    if combined is not None:
        lines.append("## combined new windows: NTREX + WMT24++ (documents resampled separately, tokens summed; no verdict)")
        write_bits(None, "new", combined)
        lines.append("")
    return "\n".join(lines) + "\n"

def run_verdict(root, meta_path, out, old_root=None, old_ref="origin/claude/2026-12-22-bits", b=B, seed=SEED, log=print):
    meta = load_meta(meta_path)
    gate, loaded, metas, old_rows, bad, cell_rows = gate_measurements(pathlib.Path(root), meta, old_root, old_ref)
    out = pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    res = dict(gates=gate, draws=b, seed=seed)
    if old_rows:
        write_csv(out / "b_gate_old32.csv",
                  ["model", "corpus", "lang", "scheme", "window", "n_new", "n_old", "lp_fp_new", "lp_fp_old", "lp_fp_rel",
                   "kl_new", "kl_old", "flip_new", "flip_old", "ok_n", "ok_lp_fp", "ok"], old_rows)
    if cell_rows:
        write_csv(out / "b_gate_old32_cells.csv",
                  ["model", "corpus", "lang", "scheme", "kl_new_sum", "kl_old_sum", "half_log2_new_over_old", "n_windows", "ok"], cell_rows)
    if not gate["passed"]:
        (out / "B_VERDICT.json").write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n")
        log("D-A22 B GATES FAILED:", gate["reasons"][:10])
        return res
    all_res = {}
    for corpus in CORPORA:
        all_res[corpus] = analyze_corpus(loaded, meta, corpus, b, seed)
        v = all_res[corpus]["corpora"]["new"]["bits"][3]["verdict"]
        log(f"D-A22 B {corpus} new u8: {v}")
    combined = analyze_combined(loaded, meta, b, seed)
    # main verdict: new NTREX 3 bits; WMT24++ printed beside; 4 bits no verdict
    res["verdict"] = all_res["ntrex"]["corpora"]["new"]["bits"][3]["verdict"]
    res["verdict_note"] = all_res["ntrex"]["corpora"]["new"]["bits"][3].get("verdict_note", "")
    res["verdict_wmt24pp"] = all_res["wmt24pp"]["corpora"]["new"]["bits"][3]["verdict"]
    res["verdict_wmt24pp_note"] = all_res["wmt24pp"]["corpora"]["new"]["bits"][3].get("verdict_note", "")
    res["corpora"] = all_res
    res["combined_new"] = combined
    # strip raw draw arrays before writing JSON
    for tres in all_res.values():
        for subset in tres["corpora"].values():
            for bits in subset["bits"].values():
                for p in bits["pairs"].values():
                    p.pop("draws", None)
    for bits in combined["bits"].values():
        for p in bits["pairs"].values():
            p.pop("draws", None)
    res_json = json.loads(json.dumps(res, ensure_ascii=False))
    (out / "B_VERDICT.json").write_text(json.dumps(res_json, ensure_ascii=False, indent=1) + "\n")
    cells_rows, eff_rows, place_rows = build_tables(meta, loaded, all_res, combined)
    write_csv(out / "b_cells.csv", ["corpus", "subset", "model", "group", "lang", "scheme", "n", "acc_fp", "acc_q", "loss_pp", "flip_pct", "kl", "correct_to_incorrect", "incorrect_to_correct"], cells_rows)
    write_csv(out / "b_effects.csv", ["corpus", "subset", "bits", "pair", "term", "point", "lo", "hi", "verdict"], eff_rows)
    write_csv(out / "b_placebo.csv", ["corpus", "subset", "bits", "pair", "placebo_pair", "point", "lo", "hi", "other_point"], place_rows)
    (out / "B_REPORT.md").write_text(render_report(meta, gate, all_res, combined), encoding="utf-8")
    return res_json

# ---------------------------------------------------------------- selftest
def _synthetic(branch_effect, b=300, seed=1):
    """Build synthetic per-draw losses for four pairs with known effect; returns boot dict."""
    rng = np.random.default_rng(seed)
    boot = {}
    # cells: model-trained language has smaller loss; branch_effect is the intended pair effect in pp
    for p in PAIRS:
        for model, taught in ((p["a"], p["x"]), (p["b"], p["y"])):
            for lang in (p["x"], p["y"], *p["placebo"]):
                # loss is 2 pp lower for the taught model; noise small; placebo/noise zero on average
                base = 5.0 + (0.4 if lang != taught else -1.6)
                if p["tag"] == "Mistral-7B":
                    base += 1.0 if lang in (p["x"], p["y"]) else 0.0
                arr = base + rng.normal(0, 0.15, b + 1)
                boot[model, lang, "u8"] = dict(loss=arr, flip=arr, acc_fp=arr, acc_q=arr, kl=arr)
    # ensure the intended effect sign/magnitude by adjusting own/sibling cells
    for p in PAIRS:
        # effect = 0.5 * (L_b(x)-L_a(x) + L_a(y)-L_b(y))
        if branch_effect == "zero":
            # own and sibling same in expectation -> result around 0
            boot[p["b"], p["x"], "u8"]["loss"][:] = boot[p["a"], p["x"], "u8"]["loss"]
            boot[p["a"], p["y"], "u8"]["loss"][:] = boot[p["b"], p["y"], "u8"]["loss"]
        elif branch_effect == "opposite":
            boot[p["b"], p["x"], "u8"]["loss"] = boot[p["a"], p["x"], "u8"]["loss"] - 1.0
            boot[p["a"], p["y"], "u8"]["loss"] = boot[p["b"], p["y"], "u8"]["loss"] - 1.0
        elif branch_effect == "not_repeated":
            # brother loss large positive (5+), own loss higher so effect tiny positive but < quarter brother
            for model, other in ((p["a"], p["b"]), (p["b"], p["a"])):
                for lang in (p["x"], p["y"]):
                    boot[model, lang, "u8"]["loss"] = 5.0 + rng.normal(0, 0.02, b + 1)
            # effect = 0.1, brother = 5 -> effect - .25*brother = -1.15
            for lang in (p["x"], p["y"]):
                # own model loss 5.05? no: own model has lower loss; sibling 5.05, own 4.95 -> effect +0.1
                mn = p["b"] if lang == p["x"] else p["a"]   # sibling model on that language
                mo = p["a"] if lang == p["x"] else p["b"]   # own model on that language
                boot[mn, lang, "u8"]["loss"] = 5.0 + rng.normal(0, 0.05, b + 1)
                boot[mo, lang, "u8"]["loss"] = 5.0 + rng.normal(0, 0.05, b + 1)
        elif branch_effect == "only_strongest":
            # all pairs positive; Mistral 8 pp, others 0.05 pp with wide noise -> 3 mean CI covers 0
            for model in (p["a"], p["b"]):
                for lang in (p["x"], p["y"]):
                    boot[model, lang, "u8"]["loss"] = 5.0 + rng.normal(0, 1.0, b + 1)
            if p["tag"] == "Mistral-7B":
                boot[p["b"], p["x"], "u8"]["loss"] = boot[p["a"], p["x"], "u8"]["loss"] + 8.0
                boot[p["a"], p["y"], "u8"]["loss"] = boot[p["b"], p["y"], "u8"]["loss"] + 8.0
    return boot


def selftest():
    ok = True

    def rec(name, cond, info=""):
        nonlocal ok
        print(f"selftest {name}: {'ok' if cond else 'FAIL'} {info}", flush=True)
        ok = ok and bool(cond)

    # verdict branches on synthetic draws
    for tag, want in (("zero", None), ("opposite", "протилежне"), ("not_repeated", "не повторено"),
                      ("only_strongest", "лише за рахунок найсильнішої пари")):
        boot = _synthetic(tag)
        pairs = {p["tag"]: pair_effect(boot, p, "u8") for p in PAIRS}
        effs = np.stack([pairs[p["tag"]]["draws"]["effect"] for p in PAIRS], 0)
        mean4 = ci(effs.mean(0))
        no_m = ci(without_mistral({p["tag"]: pairs[p["tag"]]["draws"]["effect"] for p in PAIRS}))
        brother = ci(np.mean([pairs[p["tag"]]["draws"]["brother"] for p in PAIRS], 0))
        eminus = ci(np.mean([pairs[p["tag"]]["draws"]["eminus"] for p in PAIRS], 0))
        got = verdict_rule(mean4, no_m, brother, eminus)
        if tag == "zero":
            rec("verdict_zero_not_repeated_or_undetermined", got in ("не встановлено", "не повторено"), got)
        else:
            rec(f"verdict_{tag}", got == want, f"{got} / mean4 {mean4}")
    # repeated branch: all pairs clear positive and without Mistral too
    boot = _synthetic("pass")
    for p in PAIRS:
        boot[p["b"], p["x"], "u8"]["loss"] = boot[p["a"], p["x"], "u8"]["loss"] + 1.0
        boot[p["a"], p["y"], "u8"]["loss"] = boot[p["b"], p["y"], "u8"]["loss"] + 1.0
    pairs = {p["tag"]: pair_effect(boot, p, "u8") for p in PAIRS}
    effs = np.stack([pairs[p["tag"]]["draws"]["effect"] for p in PAIRS], 0)
    mean4 = ci(effs.mean(0))
    no_m = ci(without_mistral({p["tag"]: pairs[p["tag"]]["draws"]["effect"] for p in PAIRS}))
    brother = ci(np.mean([pairs[p["tag"]]["draws"]["brother"] for p in PAIRS], 0))
    eminus = ci(np.mean([pairs[p["tag"]]["draws"]["eminus"] for p in PAIRS], 0))
    got = verdict_rule(mean4, no_m, brother, eminus)
    rec("verdict_repeated", got == "повторено", got)
    # document bootstrap: duplicating a document's windows must not change the resampling weights of documents
    meta = {"ntrex": {"windows": [dict(old=True, document="d0"), dict(old=True, document="d1"),
                                  dict(old=False, document="d2"), dict(old=False, document="d2"),
                                  dict(old=False, document="d3")]}}
    sel, cidx, D = cluster_weights(meta, "ntrex", "new")
    rec("cluster_new_windows", sel == [2, 3, 4] and D == 2 and list(cidx) == [0, 0, 1], (sel, cidx, D))
    C = doc_draws(D, b=10, seed=0)
    # each draw has exactly D=2 document picks; document d2 contributes both of its windows
    rec("cluster_draw_counts", np.all(C.sum(1) == D), C.sum(1))
    # verdict note when repeated and effect - quarter brother loss is below zero
    rec("verdict_note_less_quarter", verdict_note("повторено", {"hi": -0.1}) == "ефект менший за чверть втрати брата"
        and verdict_note("не встановлено", {"hi": -0.1}) == "")
    # old-32 gate: new rule (n, sum log p <= 1e-3; cell KL <= 0.137 bits); per-window KL/flip no threshold
    with tempfile.TemporaryDirectory() as td:
        td = pathlib.Path(td)
        old_root = td / "old"
        loaded = {}
        for corpus in CORPORA:
            for p in PAIRS:
                for model in (p["a"], p["b"]):
                    for lang in (p["x"], p["y"], *p["placebo"]):
                        loaded[model, corpus, lang] = {}
                        for sch in ("u16", "u8"):
                            loaded[model, corpus, lang][sch] = dict(
                                n=np.full(OLD_N, 10.0), lp_fp_sum=np.full(OLD_N, -100.0),
                                kl_sum=np.full(OLD_N, 1.0 if sch == "u16" else 2.0),
                                top1_changes=np.full(OLD_N, 2.0 if sch == "u16" else 5.0))
        for p in PAIRS:
            for model in (p["a"], p["b"]):
                d = old_root / f"{model}.legacy32"; d.mkdir(parents=True)
                rows = []
                for corpus, oc in (("ntrex", "ntrex"), ("wmt24pp", "wmt24pp")):
                    for lang in (p["x"], p["y"], *p["placebo"]):
                        for sch in ("fp", "u16", "u8"):
                            for wi in range(OLD_N):
                                rows.append(dict(corpus=oc, variant="a", lang=lang, partner="", scheme=sch, window=wi,
                                                 n=10, kl=0.0 if sch == "fp" else (1.0 if sch == "u16" else 2.0),
                                                 top1=0 if sch == "fp" else (2 if sch == "u16" else 5), nfp=100.0))
                hdr = ["corpus", "variant", "lang", "partner", "scheme", "window", "n", "kl", "top1", "nfp"]
                write_csv(d / "windows.csv", hdr, [[r[k] for k in hdr] for r in rows])
        rows, bad, missing, cells = gate_old32(loaded, {}, old_root=old_root)
        rec("gate_old32_match", len(bad) == 0 and len(rows) > 0 and len(missing) == 0 and len(cells) > 0, len(bad))
        # 5 % rounding of KL in one window passes (cell sum changes ~0.16 %)
        loaded["mamaylm-4b", "ntrex", "ukr"]["u8"]["kl_sum"][0] *= 1.05
        rows, bad, missing, cells = gate_old32(loaded, {}, old_root=old_root)
        rec("gate_old32_5pct_one_window_passes", len(bad) == 0, bad[:1])
        loaded["mamaylm-4b", "ntrex", "ukr"]["u8"]["kl_sum"][0] /= 1.05
        # level shift: u8 values used as u16 (cell KL ratio x2 -> 0.5 bit) fails
        saved = loaded["mamaylm-4b", "ntrex", "ukr"]["u16"]["kl_sum"].copy()
        loaded["mamaylm-4b", "ntrex", "ukr"]["u16"]["kl_sum"] = loaded["mamaylm-4b", "ntrex", "ukr"]["u8"]["kl_sum"].copy()
        rows, bad, missing, cells = gate_old32(loaded, {}, old_root=old_root)
        rec("gate_old32_level_shift_fails", len(bad) == 1 and bad[0]["metric"] == "cell_kl" and bad[0]["window"] == "cell", bad[:1])
        loaded["mamaylm-4b", "ntrex", "ukr"]["u16"]["kl_sum"] = saved
        # sum log p mismatch > 1e-3 fails
        loaded["mamaylm-4b", "ntrex", "ukr"]["u8"]["lp_fp_sum"][0] *= 1.05
        rows, bad, missing, cells = gate_old32(loaded, {}, old_root=old_root)
        rec("gate_old32_lp_fp_mismatch_fails", len(bad) == 1 and bad[0]["metric"] == "lp_fp", bad[:1])
        loaded["mamaylm-4b", "ntrex", "ukr"]["u8"]["lp_fp_sum"][0] /= 1.05
        # flip and single-window KL changes are printed in CSV without threshold
        loaded["mamaylm-4b", "ntrex", "ukr"]["u8"]["top1_changes"][0] += 1
        rows, bad, missing, cells = gate_old32(loaded, {}, old_root=old_root)
        rec("gate_old32_flip_no_threshold", len(bad) == 0, bad[:1])
    # combined new windows: separate document draws per corpus, token sums pooled, no verdict
    with tempfile.TemporaryDirectory() as td:
        meta_c = {"ntrex": {"windows": [{"old": False, "document": "a0"}, {"old": False, "document": "a1"}]},
                  "wmt24pp": {"windows": [{"old": False, "document": "b0"}]}}
        loaded_c = {}
        for corpus in CORPORA:
            nw = 2 if corpus == "ntrex" else 1
            for p in PAIRS:
                for model in (p["a"], p["b"]):
                    for lang in (p["x"], p["y"], *p["placebo"]):
                        loaded_c.setdefault((model, corpus, lang), {})
                        for sch in SCHEMES:
                            loaded_c[model, corpus, lang][sch] = dict(
                                n=np.full(nw, 100.0), kl_sum=np.full(nw, 1.0), top1_changes=np.full(nw, 5.0),
                                correct_fp=np.full(nw, 70.0), correct_q=np.full(nw, 60.0),
                                correct_to_incorrect=np.full(nw, 10.0), incorrect_to_correct=np.full(nw, 0.0))
        comb = analyze_combined(loaded_c, meta_c, b=20, seed=0)
        rec("combined_new_pools_both_corpora", comb["windows"] == 3 and comb["documents"] == 3
            and 3 in comb["bits"] and comb["bits"][3]["verdict"] is None
            and np.isfinite(comb["bits"][3]["mean4"]["point"]), comb["bits"][3]["mean4"])
    # run_verdict on synthetic files: missing meta / different card return reasons in B_VERDICT.json;
    # combined KL is pooled as sum(KL)/sum(n), not half the sum of sums
    with tempfile.TemporaryDirectory() as td:
        td = pathlib.Path(td)
        root = td / "measure"; oldroot = td / "old"
        meta_v = {"ntrex": {"n_windows": 34, "n_new": 2,
                            "windows": [{"old": True, "document": f"d{i}"} for i in range(32)]
                                       + [{"old": False, "document": "d0"}, {"old": False, "document": "d3"}]},
                  "wmt24pp": {"n_windows": 34, "n_new": 2,
                              "windows": [{"old": True, "document": f"w{i}"} for i in range(32)]
                                         + [{"old": False, "document": "w0"}, {"old": False, "document": "w3"}]}}
        metas_written = {}
        for p in PAIRS:
            for model in (p["a"], p["b"]):
                d = root / f"{model}.legacy32"; d.mkdir(parents=True)
                mtxt = json.dumps(dict(model=model, regime="legacy32", ids_group=GROUP[model],
                                       info={"gpus": ["T4"]}, runs={}))
                (d / "meta.json").write_text(mtxt); metas_written[model] = mtxt
                od = oldroot / f"{model}.legacy32"; od.mkdir(parents=True)
                oldrows, newrows = [], {}
                for corpus, oc in (("ntrex", "ntrex"), ("wmt24pp", "wmt24pp")):
                    nn = 100.0 if corpus == "ntrex" else 300.0
                    for lang in (p["x"], p["y"], *p["placebo"]):
                        for wi in range(34):
                            for sch in ("fp", "u16", "u8"):
                                cf = 70.0
                                own = (model == p["a"] and lang == p["x"]) or (model == p["b"] and lang == p["y"])
                                if sch == "fp":
                                    cq, kl, top = cf, 0.0, 0.0
                                elif sch == "u16":
                                    cq, kl, top = cf - (3.0 if own else 6.0), (1.0 if corpus == "ntrex" else 3.0), 3.0 if own else 6.0
                                else:
                                    cq, kl, top = cf - (5.0 if own else 12.0), (2.0 if corpus == "ntrex" else 6.0), 5.0 if own else 12.0
                                row = dict(corpus=corpus + "_full", lang=lang, scheme=sch, window=wi, n=nn,
                                           lp_fp_sum=-100.0, kl_sum=kl, top1_changes=top,
                                           correct_fp=cf, correct_q=cq,
                                           correct_to_incorrect=max(0.0, cf - cq),
                                           incorrect_to_correct=max(0.0, cq - cf))
                                newrows.setdefault((corpus + "_full", lang), []).append(row)
                                if wi < 32:
                                    oldrows.append(dict(corpus=oc, variant="a", lang=lang, partner="",
                                                        scheme=sch, window=wi, n=nn, kl=kl, top1=top, nfp=100.0))
                hdr_old = ["corpus", "variant", "lang", "partner", "scheme", "window", "n", "kl", "top1", "nfp"]
                write_csv(od / "windows.csv", hdr_old, [[r[k] for k in hdr_old] for r in oldrows])
                fn = ["corpus", "lang", "scheme", "window", "n", "lp_fp_sum", "kl_sum", "correct_fp", "correct_q",
                      "correct_to_incorrect", "incorrect_to_correct", "top1_changes"]
                for (corpus, lang), rows in newrows.items():
                    write_csv(d / f"{corpus}_{lang}.csv", fn, [[r[k] for k in fn] for r in rows])
        meta_p = td / "meta.json"; meta_p.write_text(json.dumps(meta_v))
        out_ok = td / "out_ok"
        res_ok = run_verdict(root, meta_p, out_ok, old_root=oldroot, b=20, log=lambda *x: None)
        ck = res_ok.get("combined_new", {}).get("cells", {}).get("bielik-7b|pol|u16", {})
        rec("run_verdict_combined_kl_weighted", res_ok["gates"]["passed"]
            and abs(ck.get("kl", -1) - 0.01) < 1e-12, ck.get("kl"))
        # missing meta -> reason in B_VERDICT.json, no exception
        mp = root / "bielik-7b.legacy32" / "meta.json"; mp.unlink()
        try:
            res_missing = run_verdict(root, meta_p, td / "out_missing", old_root=oldroot, b=20, log=lambda *x: None)
            good_miss = (res_missing["gates"]["passed"] is False
                         and any("missing meta" in r for r in res_missing["gates"]["reasons"])
                         and (td / "out_missing" / "B_VERDICT.json").exists())
            rec("run_verdict_missing_meta_returns_reason", good_miss, res_missing["gates"]["reasons"][:1])
        except Exception as e:
            rec("run_verdict_missing_meta_returns_reason", False, repr(e))
        mp.write_text(metas_written["bielik-7b"])
        # different card in a pair -> reason in B_VERDICT.json, no exception
        mm = json.loads(metas_written["bielik-7b"]); mm["info"]["gpus"] = ["A100"]
        mp.write_text(json.dumps(mm))
        try:
            res_hw = run_verdict(root, meta_p, td / "out_hw", old_root=oldroot, b=20, log=lambda *x: None)
            good_hw = (res_hw["gates"]["passed"] is False
                       and any("different hardware" in r for r in res_hw["gates"]["reasons"])
                       and (td / "out_hw" / "B_VERDICT.json").exists())
            rec("run_verdict_different_hardware_returns_reason", good_hw, res_hw["gates"]["reasons"][:1])
        except Exception as e:
            rec("run_verdict_different_hardware_returns_reason", False, repr(e))
        mp.write_text(metas_written["bielik-7b"])
    # actual bits_measure.py run on a tiny model CPU with the new full ids layout and new columns
    import torch
    import transformers as tf
    with tempfile.TemporaryDirectory() as td:
        td = pathlib.Path(td)
        cfg = tf.LlamaConfig(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=1,
                             num_attention_heads=2, num_key_value_heads=1, head_dim=32, max_position_embeddings=256)
        tiny = td / "tiny"
        tf.LlamaForCausalLM(cfg).float().save_pretrained(str(tiny))
        ids_dir = td / "ids"; ids_dir.mkdir()
        lines = [" ".join(str(t) for t in ids) for ids in ([5, 7, 9, 11, 13, 15, 17, 19, 21, 23], [6, 8, 10, 12, 14, 16, 18, 20, 22])]
        body = ("\n".join(lines) + "\n").encode()
        (ids_dir / "ntrex_full_qwen_nobos_eng.ids").write_bytes(body)
        (ids_dir.parent / "ids_meta.json").write_text(json.dumps({"groups": {"qwen_nobos": {"bos": None, "files": {"ntrex_full_qwen_nobos_eng.ids": {"sha256": hashlib.sha256(body).hexdigest()}}}}}))
        outp = td / "out"
        cmd = [sys.executable, str(ROOT / "scripts/bits_measure.py"), "--model", "qwen3-1.7b", "--model-dir", str(tiny),
               "--stage", "ntrex_full", "--langs", "eng", "--device", "cpu", "--regime", "legacy32",
               "--threads", "2", "--max-windows", "2", "--eager-windows", "0", "--ids-dir", str(ids_dir), "--out", str(outp)]
        cp = subprocess.run(cmd, capture_output=True, text=True)
        csvp = outp / "qwen3-1.7b.legacy32" / "ntrex_full_eng.csv"
        good = cp.returncode == 0 and csvp.exists()
        if good:
            rr = list(csv.DictReader(open(csvp)))
            hdr = set(rr[0])
            need = {"correct_fp", "correct_q", "correct_to_incorrect", "incorrect_to_correct"}
            good = need <= hdr and len(rr) == 2 * 3
            for r in rr:
                if "fp" in r["scheme"]:
                    good = good and float(r["correct_fp"]) == float(r["correct_q"]) and float(r["correct_to_incorrect"]) == float(r["incorrect_to_correct"]) == 0
                else:
                    good = good and abs((float(r["correct_fp"]) - float(r["correct_q"])) -
                                        (float(r["correct_to_incorrect"]) - float(r["incorrect_to_correct"]))) < 1e-9
        rec("runner_bits_measure_new_columns_tiny", good, (cp.returncode, cp.stderr[-200:] if cp.returncode else ""))
    meta_full = load_meta() if META_DEFAULT.exists() else None
    if meta_full is not None:
        # verify only the ordering/hash invariants of the committed ids metadata (no measurement required)
        rec("ids_n_old32", meta_full["ntrex"]["n_windows"] == 214 and meta_full["ntrex"]["n_new"] == 182 and
            meta_full["wmt24pp"]["n_windows"] == 118 and meta_full["wmt24pp"]["n_new"] == 86)
        old_first = all(w.get("old", i < 32) == (i < 32) for k in ("ntrex", "wmt24pp") for i, w in enumerate(meta_full[k]["windows"]))
        rec("ids_old_first32", old_first)
    print(f"selftest RESULT: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("verdict")
    v.add_argument("--root", default=str(D22 / "measure"), help="directory with <model>.legacy32/ outputs")
    v.add_argument("--meta", default=str(META_DEFAULT))
    v.add_argument("--out", default=str(D22 / "B"))
    v.add_argument("--old-root", default=None)
    v.add_argument("--old-ref", default="origin/claude/2026-12-22-bits")
    v.add_argument("--draws", type=int, default=B)
    v.add_argument("--seed", type=int, default=SEED)
    sub.add_parser("selftest")
    a = ap.parse_args()
    if a.cmd == "selftest":
        sys.exit(selftest())
    res = run_verdict(a.root, a.meta, a.out, a.old_root, a.old_ref, a.draws, a.seed)
    print(json.dumps({k: res.get(k) for k in ("gates", "verdict", "verdict_wmt24pp")}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
