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
    fields = ("n", "kl_sum", "top1_changes", "correct_fp", "correct_q", "correct_to_incorrect", "incorrect_to_correct")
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
    Returns (rows, discrepancies, missing_old). KL: relative difference <= 1e-3; flip (= top1_changes) must be
    equal; tokens n must be equal. Cells absent from the historical CSV are reported as missing, not as failures."""
    rows, bad, missing = [], [], []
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
                                                  and r["lang"] == lang
                                                  and r["scheme"] in ("u8", "u16") and int(r["window"]) < OLD_N]
                for lang in langs:
                    new = loaded[model, corpus, lang]
                    old_rows = old_cache[model][lang]
                    for sch in ("u16", "u8"):
                        o = {}
                        for r in old_rows:
                            if r["scheme"] == sch:
                                o[int(r["window"])] = r
                        for wi in range(OLD_N):
                            if wi not in o:
                                missing.append(dict(model=model, corpus=corpus, lang=lang, scheme=sch, window=wi))
                                continue
                            r = o[wi]
                            nn = float(new[sch]["n"][wi])
                            old_n = float(r["n"])
                            ok_n = nn == old_n
                            new_kl, old_kl = float(new[sch]["kl_sum"][wi]), float(r["kl"])
                            rel = abs(new_kl - old_kl) / max(abs(old_kl), 1e-30)
                            ok_kl = rel <= 1e-3
                            new_flip = float(new[sch]["top1_changes"][wi])
                            old_flip = float(r["top1"])
                            ok_flip = new_flip == old_flip
                            ok = bool(ok_n and ok_kl and ok_flip)
                            rows.append(dict(model=model, corpus=corpus, lang=lang, scheme=sch, window=wi,
                                             n_new=nn, n_old=old_n, kl_new=new_kl, kl_old=old_kl, kl_rel=rel,
                                             flip_new=new_flip, flip_old=old_flip, ok=int(ok)))
                            if not ok:
                                bad.append(dict(model=model, corpus=corpus, lang=lang, scheme=sch, window=wi,
                                                metric=("n" if not ok_n else "") + ("kl" if not ok_kl else "") + ("flip" if not ok_flip else ""),
                                                n=(nn, old_n), kl=(new_kl, old_kl), rel=rel, flip=(new_flip, old_flip), ok=False))
    return rows, bad, missing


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
        return dict(passed=False, reasons=sorted(set(reasons))), loaded, metas, [], []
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
        return dict(passed=False, reasons=sorted(set(reasons))), loaded, metas, [], []
    rows, bad, missing = gate_old32(loaded, meta, old_root, old_ref)
    gate = dict(passed=len(bad) == 0, reasons=[f"old32 mismatch: {b}" for b in bad[:20]], n_discrepancies=len(bad),
                n_compared=len(rows), n_missing_old=len(missing))
    return gate, loaded, metas, rows, bad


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


def bootstrap_corpus(loaded, meta, corpus, subset, b=B, seed=SEED):
    """Return all per-model/language/scheme bootstrap arrays (draws [B+1]) and point cells."""
    windows, cidx, D = cluster_weights(meta, corpus, subset)
    C = doc_draws(D, b, seed)
    boot, cells = {}, {}
    for model in MODELS:
        p = next(p for p in PAIRS if model in (p["a"], p["b"]))
        langs = (p["x"], p["y"], *p["placebo"])
        for lang in langs:
            for sch in SCHEMES:
                d = loaded[model, corpus, lang][sch]
                fields = ("n", "correct_fp", "correct_q", "top1_changes", "kl_sum")
                S = {f: cluster_sums(d[f], windows, cidx, D) for f in fields}
                N = C @ S["n"]
                acc_fp = (C @ S["correct_fp"]) / N
                acc_q = (C @ S["correct_q"]) / N
                flip = 100 * (C @ S["top1_changes"]) / N
                kl = (C @ S["kl_sum"]) / N
                boot[model, lang, sch] = dict(acc_fp=acc_fp, acc_q=acc_q, loss=100 * (acc_fp - acc_q),
                                              flip=flip, kl=kl,
                                              n=float(d["n"][windows].sum()),
                                              correct_fp=float(d["correct_fp"][windows].sum()),
                                              correct_q=float(d["correct_q"][windows].sum()),
                                              top1=float(d["top1_changes"][windows].sum()))
                cells[model, lang, sch] = dict(n=float(d["n"][windows].sum()), acc_fp=float(acc_fp[0]),
                                               acc_q=float(acc_q[0]), loss_pp=float(100 * (acc_fp[0] - acc_q[0])),
                                               flip_pct=float(flip[0]), kl=float(kl[0]),
                                               c2w=float(d["correct_to_incorrect"][windows].sum()),
                                               w2c=float(d["incorrect_to_correct"][windows].sum()))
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


def verdict_rule(eff, without, brother, eminus):
    """PLAN amendment 1/2. Returns a Ukrainian verdict string.
    'не повторено' is checked first as the disproof branch (as in D-A17); 'повторено' needs
    the lower bound above 0 for all four pairs and for the three without Mistral-7B."""
    if eff["lo"] > 0:
        return "повторено" if without["lo"] > 0 else "лише за рахунок найсильнішої пари"
    if eff["hi"] < 0:
        return "протилежне"
    if brother["lo"] > 0 and eminus["hi"] < 0:
        return "не повторено"
    return "не встановлено"


def analyze_corpus(loaded, meta, corpus, b=B, seed=SEED):
    out = {"corpora": {}, "tables": {}}
    for subset in ("new", "old32"):
        boot, cells, C, windows, D = bootstrap_corpus(loaded, meta, corpus, subset, b, seed)
        res = {"subset": subset, "windows": len(windows), "documents": D, "bits": {}}
        for sch, bits in (("u8", 3), ("u16", 4)):
            pairs = {p["tag"]: pair_effect(boot, p, sch) for p in PAIRS}
            effs = np.stack([pairs[p["tag"]]["draws"]["effect"] for p in PAIRS], 0)
            mean4 = ci(effs.mean(0))
            no_m = ci(without_mistral({p["tag"]: pairs[p["tag"]]["draws"]["effect"] for p in PAIRS}))
            pair_brother = {p["tag"]: pairs[p["tag"]]["brother_loss"] for p in PAIRS}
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
                verdict=v, placebo=placebos)
        res["cells"] = {f"{m}|{l}|{s}": v for (m, l, s), v in cells.items()}
        out["corpora"][subset] = res
    return out


def pair_effect_from_mean(effs):
    return dict(effect=ci(effs.mean(0)),
                by_pair={p["tag"]: ci(effs[i]) for i, p in enumerate(PAIRS)})


def build_tables(meta, loaded, all_res):
    cells_rows, eff_rows, place_rows = [], [], []
    for corpus, tres in all_res.items():
        for subset, res in tres["corpora"].items():
            for key, c in res["cells"].items():
                m, l, s = key.split("|")
                cells_rows.append([corpus, subset, m, GROUP[m], l, s, int(c["n"]), f"{c['acc_fp']:.6f}", f"{c['acc_q']:.6f}",
                                   f"{c['loss_pp']:.4f}", f"{c['flip_pct']:.5f}", f"{c['kl']:.8g}", int(c["c2w"]), int(c["w2c"])])
            for bits, br in res["bits"].items():
                for p in PAIRS:
                    r = br["pairs"][p["tag"]]
                    for name in ("lang_x", "lang_y", "effect", "brother_loss", "own_loss", "effect_minus_quarter_brother", "flip_effect"):
                        q = r[name]
                        eff_rows.append([corpus, subset, bits, p["tag"], name, f"{q['point']:.5f}", f"{q['lo']:.5f}", f"{q['hi']:.5f}", br["verdict"] or ""])
                    pl = br["placebo"][p["tag"]]
                    place_rows.append([corpus, subset, bits, p["tag"], pl["max_pair"], f"{pl['max']['point']:.5f}", f"{pl['max']['lo']:.5f}", f"{pl['max']['hi']:.5f}",
                                       f"{pl['pairs'][pl['max_pair']]['point']:.5f}"])
                q = br["mean4"]
                eff_rows.append([corpus, subset, bits, "mean4", "effect", f"{q['point']:.5f}", f"{q['lo']:.5f}", f"{q['hi']:.5f}", br["verdict"] or ""])
                q = br["mean4_without_mistral"]
                eff_rows.append([corpus, subset, bits, "mean4_without_mistral", "effect", f"{q['point']:.5f}", f"{q['lo']:.5f}", f"{q['hi']:.5f}", br["verdict"] or ""])
                for name in ("brother_loss", "own_loss", "effect_minus_quarter_brother"):
                    q = br[name]
                    eff_rows.append([corpus, subset, bits, "mean4", name, f"{q['point']:.5f}", f"{q['lo']:.5f}", f"{q['hi']:.5f}", br["verdict"] or ""])
    return cells_rows, eff_rows, place_rows


def render_report(meta, gate, all_res):
    lines = ["# D-A22 part B: next-token accuracy on full NTREX and WMT24++", ""]
    lines += [f"- Windows: NTREX {meta['ntrex']['n_windows']} (32 old, {meta['ntrex']['n_new']} new), "
              f"WMT24++ {meta['wmt24pp']['n_windows']} (32 old, {meta['wmt24pp']['n_new']} new).",
              "- Verdict is on 3 bits (u8), new NTREX windows only; document bootstrap 10 000, seed 0.",
              "- Effect = mean over two taught languages of [loss in sibling - loss in own model]; loss = accuracy(fp) - accuracy(compressed), percentage points.",
              f"- Old-32 gate: {'PASS' if gate['passed'] else 'FAIL'}; discrepancies: {gate.get('n_discrepancies', 0)}.", ""]
    for corpus, tres in all_res.items():
        lines.append(f"## {corpus}")
        for subset in ("new", "old32"):
            r = tres["corpora"][subset]
            lines.append(f"### {subset} ({r['windows']} windows, {r['documents']} documents)")
            for bits in (3, 4):
                b = r["bits"][bits]
                lines.append(f"- {bits} bits ({b['scheme']}): mean4 {b['mean4']['point']:+.3f} "
                             f"[{b['mean4']['lo']:+.3f}, {b['mean4']['hi']:+.3f}], without Mistral "
                             f"{b['mean4_without_mistral']['point']:+.3f} [{b['mean4_without_mistral']['lo']:+.3f}, {b['mean4_without_mistral']['hi']:+.3f}], "
                             f"verdict: {b['verdict'] or 'без вердикту'}")
                for p in PAIRS:
                    q = b["pairs"][p["tag"]]["effect"]
                    pl = b["placebo"][p["tag"]]
                    lines.append(f"  - {p['tag']}: {q['point']:+.3f} [{q['lo']:+.3f}, {q['hi']:+.3f}] "
                                 f"(lang {p['x']} {b['pairs'][p['tag']]['lang_x']['point']:+.3f}, {p['y']} {b['pairs'][p['tag']]['lang_y']['point']:+.3f}); "
                                 f"placebo {pl['max_pair']} {pl['max']['point']:+.3f} [{pl['max']['lo']:+.3f}, {pl['max']['hi']:+.3f}]; "
                                 f"flip effect {b['pairs'][p['tag']]['flip_effect']['point']:+.3f} pp")
                    if bits == 3 and subset == "new" and abs(pl["max"]["point"]) >= abs(q["point"]):
                        lines.append(f"    - у цій парі різниця не більша, ніж між невченими мовами, тому навчанню її приписати не можна.")
            lines.append("")
    return "\n".join(lines) + "\n"


def run_verdict(root, meta_path, out, old_root=None, old_ref="origin/claude/2026-12-22-bits", b=B, seed=SEED, log=print):
    meta = load_meta(meta_path)
    gate, loaded, metas, old_rows, bad = gate_measurements(pathlib.Path(root), meta, old_root, old_ref)
    out = pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    res = dict(gates=gate, draws=b, seed=seed)
    if old_rows:
        write_csv(out / "b_gate_old32.csv",
                  ["model", "corpus", "lang", "scheme", "window", "n_new", "n_old", "kl_new", "kl_old", "kl_rel", "flip_new", "flip_old", "ok"], old_rows)
    if not gate["passed"]:
        (out / "B_VERDICT.json").write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n")
        log("D-A22 B GATES FAILED:", gate["reasons"][:10])
        return res
    all_res = {}
    for corpus in CORPORA:
        all_res[corpus] = analyze_corpus(loaded, meta, corpus, b, seed)
        v = all_res[corpus]["corpora"]["new"]["bits"][3]["verdict"]
        log(f"D-A22 B {corpus} new u8: {v}")
    # main verdict: new NTREX 3 bits; WMT24++ printed beside; 4 bits no verdict
    res["verdict"] = all_res["ntrex"]["corpora"]["new"]["bits"][3]["verdict"]
    res["verdict_wmt24pp"] = all_res["wmt24pp"]["corpora"]["new"]["bits"][3]["verdict"]
    res["corpora"] = all_res
    # strip raw draw arrays before writing JSON
    for tres in all_res.values():
        for subset in tres["corpora"].values():
            for bits in subset["bits"].values():
                for p in bits["pairs"].values():
                    p.pop("draws", None)
    res_json = json.loads(json.dumps(res, ensure_ascii=False))
    (out / "B_VERDICT.json").write_text(json.dumps(res_json, ensure_ascii=False, indent=1) + "\n")
    cells_rows, eff_rows, place_rows = build_tables(meta, loaded, all_res)
    write_csv(out / "b_cells.csv", ["corpus", "subset", "model", "group", "lang", "scheme", "n", "acc_fp", "acc_q", "loss_pp", "flip_pct", "kl", "correct_to_incorrect", "incorrect_to_correct"], cells_rows)
    write_csv(out / "b_effects.csv", ["corpus", "subset", "bits", "pair", "term", "point", "lo", "hi", "verdict"], eff_rows)
    write_csv(out / "b_placebo.csv", ["corpus", "subset", "bits", "pair", "placebo_pair", "point", "lo", "hi", "other_point"], place_rows)
    (out / "B_REPORT.md").write_text(render_report(meta, gate, all_res), encoding="utf-8")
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
    # gate old32: matching files pass, a KL change >1e-3 or a flip change fails
    # old-32 gate on synthetic old CSV / new rows: matching passes, KL or flip mismatch fails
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
                                n=np.full(OLD_N, 10.0), kl_sum=np.full(OLD_N, 1.0 if sch == "u16" else 2.0),
                                top1_changes=np.full(OLD_N, 2.0 if sch == "u16" else 5.0))
        for p in PAIRS:
            for model in (p["a"], p["b"]):
                d = old_root / f"{model}.legacy32"; d.mkdir(parents=True)
                rows = []
                for corpus, oc in (("ntrex", "ntrex"), ("wmt24pp", "wmt24pp")):
                    for lang in (p["x"], p["y"], *p["placebo"]):
                        for sch in ("u16", "u8"):
                            for wi in range(OLD_N):
                                rows.append(dict(corpus=oc, variant="a", lang=lang, partner="", scheme=sch, window=wi,
                                                 n=10, kl=1.0 if sch == "u16" else 2.0,
                                                 top1=2 if sch == "u16" else 5))
                write_csv(d / "windows.csv", ["corpus", "variant", "lang", "partner", "scheme", "window", "n", "kl", "top1"], [[r[k] for k in ("corpus", "variant", "lang", "partner", "scheme", "window", "n", "kl", "top1")] for r in rows])
        rows, bad, missing = gate_old32(loaded, {}, old_root=old_root)
        rec("gate_old32_match", len(bad) == 0 and len(rows) > 0 and len(missing) == 0, len(bad))
        loaded["mamaylm-4b", "ntrex", "ukr"]["u8"]["kl_sum"][0] *= 1.002
        rows, bad, missing = gate_old32(loaded, {}, old_root=old_root)
        rec("gate_old32_kl_mismatch_caught", len(bad) == 1 and "kl" in bad[0]["metric"], bad[:1])
        loaded["mamaylm-4b", "ntrex", "ukr"]["u8"]["kl_sum"][0] /= 1.002
        loaded["mamaylm-4b", "ntrex", "ukr"]["u8"]["top1_changes"][0] += 1
        rows, bad, missing = gate_old32(loaded, {}, old_root=old_root)
        rec("gate_old32_flip_mismatch_caught", len(bad) == 1 and "flip" in bad[0]["metric"], bad[:1])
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
