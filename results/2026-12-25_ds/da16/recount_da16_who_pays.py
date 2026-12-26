#!/usr/bin/env python3
"""Independent descriptive D-A16 first-base 'who pays' decomposition from raw windows.csv @4c92d71e.

Measure without English anchor: 0.5*log2(KL_model(lang) / KL_base(lang)) at L=16 per token:
  - cache: u16 on NTREX and WMT24++;
  - weights: w16 on NTREX (ntrexwq).
For each corpus:
  (a) taught-language saving: mean over taught cells (ukr in UK-1,UK-2; bul in BG-1,BG-2) of
      0.5*log2(KL_base(lang) / KL_run(lang));
  (b) same language dearer in the sibling: mean over sibling cells (ukr in BG-1,BG-2; bul in UK-1,UK-2) of
      0.5*log2(KL_run(lang) / KL_base(lang));
  (c) share = a / (a + b).
Also per-language a/b/share and English change per run: 0.5*log2(KL_run(eng) / KL_base(eng)).
Paired window bootstrap: 10 000 draws, seed 0, same windows for all models/languages; row 0 = full sample.
Reads only via git show from origin/claude/2026-12-19-colab @ 4c92d71e. Does not open paper's number.
"""
from __future__ import annotations

import csv
import io
import json
import pathlib
import subprocess
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[3]
HERE = pathlib.Path(__file__).resolve().parent
REF = "4c92d71e"
BASE = "results/2026-12-22_req/core_da16/measure/main"
B = 10000
SEED = 0


def show(path: str) -> str:
    return subprocess.check_output(["git", "-C", str(ROOT), "show", f"{REF}:{BASE}/{path}"], text=True)


def kl16_boot(rel_dir: str, corpus: str, scheme: str, lang: str, C: np.ndarray) -> np.ndarray:
    rows = list(csv.DictReader(io.StringIO(show(f"{rel_dir}/windows.csv"))))
    vals = {}
    for r in rows:
        if r["corpus"] == corpus and r["lang"] == lang and r["scheme"] == scheme:
            vals[int(r["window"])] = (float(r["n"]), float(r["kl_sum"]))
    ws = sorted(vals)
    n = np.array([vals[w][0] for w in ws], dtype=float)
    kl = np.array([vals[w][1] for w in ws], dtype=float)
    return (C @ kl) / (C @ n)


def ci(arr: np.ndarray) -> dict:
    arr = np.asarray(arr, float)
    x = arr[1:][np.isfinite(arr[1:])]
    return dict(point=float(arr[0]), lo=float(np.percentile(x, 2.5)), hi=float(np.percentile(x, 97.5)),
                nan=int((~np.isfinite(arr[1:])).sum()))


def fmt(q: dict) -> str:
    return f"{q['point']:+.4f} [{q['lo']:+.4f}, {q['hi']:+.4f}]"


def analyze(label: str, corpus: str, scheme: str, runs: dict[str, str], suffix: str):
    C = np.random.default_rng(SEED).integers(0, 32, (B, 32))
    Cc = np.zeros((B + 1, 32), float)
    Cc[0] = 1.0
    np.add.at(Cc, (np.repeat(np.arange(1, B + 1), 32), C.ravel()), 1.0)
    base_dir = f"base{suffix}"
    kl = {}
    for m, d in {"base": base_dir, **runs}.items():
        kl[m] = {lang: kl16_boot(d, corpus, scheme, lang, Cc) for lang in ("eng", "ukr", "bul")}

    def chg(m, lang):
        return 0.5 * np.log2(kl[m][lang] / kl["base"][lang])

    taught_cells = [("ukr", "UK-1"), ("ukr", "UK-2"), ("bul", "BG-1"), ("bul", "BG-2")]
    sib_cells = [("ukr", "BG-1"), ("ukr", "BG-2"), ("bul", "UK-1"), ("bul", "UK-2")]
    a_cells = {f"{lang}:{m}": -chg(m, lang) for lang, m in taught_cells}
    b_cells = {f"{lang}:{m}": chg(m, lang) for lang, m in sib_cells}
    a = np.mean(np.stack([a_cells[k] for k in a_cells], 0), 0)
    b = np.mean(np.stack([b_cells[k] for k in b_cells], 0), 0)
    share = a / (a + b)
    # per language
    per_lang = {}
    for lang, own in (("ukr", "UK"), ("bul", "BG")):
        own_runs = [f"{own}-{i}" for i in (1, 2)]
        sib_runs = [f"{'BG' if own == 'UK' else 'UK'}-{i}" for i in (1, 2)]
        al = np.mean(np.stack([-chg(r, lang) for r in own_runs], 0), 0)
        bl = np.mean(np.stack([chg(r, lang) for r in sib_runs], 0), 0)
        per_lang[lang] = dict(a=ci(al), b=ci(bl), share=ci(al / (al + bl)))
    eng = {m: ci(chg(m, "eng")) for m in ("UK-1", "UK-2", "BG-1", "BG-2")}
    out = dict(corpus=corpus, scheme=scheme, runs=runs, a=ci(a), b=ci(b), share=ci(share),
               per_language=per_lang, english_change=eng, cells_taught={k: ci(v) for k, v in a_cells.items()}, cells_sibling={k: ci(v) for k, v in b_cells.items()})
    for key in ("a", "b", "share"):
        print(f"{label} {key}: {fmt(out[key])}")
    for lang, v in per_lang.items():
        print(f"{label} {lang}: a {fmt(v['a'])} b {fmt(v['b'])} share {fmt(v['share'])}")
    for m, q in eng.items():
        print(f"{label} eng {m}: {fmt(q)}")
    return out


def main() -> int:
    cache_runs = {n: n for n in ("UK-1", "UK-2", "BG-1", "BG-2")}
    wq_runs = {n: f"{n}_wq" for n in ("UK-1", "UK-2", "BG-1", "BG-2")}
    res = {
        "source_ref": REF,
        "bootstrap": dict(draws=B, seed=SEED, method="paired over 32 windows, same draws for all models/languages; row 0 full sample"),
        "corpora": {
            "ntrex": analyze("ntrex", "ntrex", "u16", cache_runs, ""),
            "wmt24pp": analyze("wmt24pp", "wmt24pp", "u16", cache_runs, ""),
            "ntrexwq": analyze("ntrexwq", "ntrexwq", "w16", wq_runs, "_wq"),
        },
    }
    (HERE / "recount_who_pays.json").write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    lines = [
        "# D-A16 first base: descriptive 'who pays' decomposition (no English anchor)",
        "",
        f"Raw `windows.csv` @ `origin/claude/2026-12-19-colab` `{REF}`; measure `0.5*log2(KL_model(lang)/KL_base(lang))` "
        "at L=16 per token (u16 cache NTREX/WMT24++; w16 weights NTREX). Paired window bootstrap 10 000, seed 0; "
        "row 0 = full sample.",
        "",
        "| Corpus | a: taught cheaper | b: sibling dearer | share a/(a+b) |",
        "|---|---|---|---|",
    ]
    for c in ("ntrex", "wmt24pp", "ntrexwq"):
        r = res["corpora"][c]
        lines.append(f"| {c} | {fmt(r['a'])} | {fmt(r['b'])} | {fmt(r['share'])} |")
    lines += ["", "## Per language", "", "| Корпус | Мова | a | b | share |", "|---|---|---|---|---|"]
    for c in ("ntrex", "wmt24pp", "ntrexwq"):
        for lang, v in res["corpora"][c]["per_language"].items():
            lines.append(f"| {c} | {lang} | {fmt(v['a'])} | {fmt(v['b'])} | {fmt(v['share'])} |")
    lines += ["", "## English change per run (0.5·log2 KL_run / KL_base)", "",
              "| Корпус | Прогін | Зміна |", "|---|---|---|"]
    for c in ("ntrex", "wmt24pp", "ntrexwq"):
        for m, q in res["corpora"][c]["english_change"].items():
            lines.append(f"| {c} | {m} | {fmt(q)} |")
    (HERE / "RECOUNT_WHO_PAYS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote", HERE / "RECOUNT_WHO_PAYS.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
