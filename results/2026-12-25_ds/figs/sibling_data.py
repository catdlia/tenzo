#!/usr/bin/env python3
"""Raw-data loader and sibling-effect computation for the paper figures (four pairs, cache and weights).

Reads raw per-window CSVs from the pinned git commits:
  support data: results/2026-12-22_support/data/<model>.legacy32/windows.csv
  support weights: results/2026-12-22_support/wq_siblings/<model>.legacy32/ntrexwq_*.csv
  D-A13 raw bits/wq: results/2026-12-22_req/core_da13/{bits,wq}/<model>.legacy32/*.csv
on origin/claude/2026-12-22-bits and origin/claude/2026-12-19-colab.
No JSON verdict files are read; delta and paired-window bootstrap (10,000, seed 0) are recomputed.
"""
import csv
import io
import json
import pathlib
import subprocess
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "scripts"))
import bits_da16 as D16  # noqa: E402

BITS_COMMIT = "d2ed5d9a9b1d02b9659958bbc63cb76daf7db231"
COL_COMMIT = "21ee6b4cd53e9e6f71f89ecb8105a7f8bec3f1df"
SEED = 0
B = 10000
LEVELS = (8, 11, 16, 23, 32, 64)
PAIRS = [
    dict(id="4b", label="Gemma-3-4B", mA="mamaylm-4b", lA="ukr", mB="bggpt-4b", lB="bul", source="support"),
    dict(id="9b", label="Gemma-2-9B", mA="mamaylm-9b", lA="ukr", mB="bggpt-9b", lB="bul", source="support"),
    dict(id="7b", label="Mistral-7B", mA="bielik-7b", lA="pol", mB="leolm-7b", lB="deu", source="support"),
    dict(id="llama2", label="Llama-2-7B", mA="qra-7b", lA="pol", mB="leolm-llama2-7b", lB="deu", source="raw"),
]


def git_show(commit, path):
    p = subprocess.run(["git", "show", f"{commit}:{path}"], cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    if p.returncode != 0:
        raise FileNotFoundError(f"{commit}:{path}")
    return p.stdout.decode("utf-8")


def git_ls(commit, prefix):
    out = subprocess.check_output(["git", "ls-tree", "-r", "--name-only", commit, prefix], cwd=ROOT).decode()
    return out.splitlines()


def _empty():
    return {}


def load_support_windows(model, corpus, prefix="u"):
    candidates = [f"results/2026-12-22_support/data/{model}.legacy32/windows.csv",
                  f"results/2026-12-22_bits/data/{model}.legacy32/windows.csv"]
    text = None
    for path in candidates:
        try:
            text = git_show(BITS_COMMIT, path)
            break
        except Exception:
            continue
    assert text is not None, f"no windows.csv for {model} at {BITS_COMMIT}"
    out = {}
    for r in csv.DictReader(io.StringIO(text)):
        if r.get("variant", "a") != "a" or r["corpus"] != corpus or r["scheme"] not in {f"{prefix}{L}" for L in LEVELS}:
            continue
        d = out.setdefault(r["lang"], {}).setdefault(r["scheme"], {})
        d[int(r["window"])] = (float(r["n"]), float(r.get("kl", r.get("kl_sum"))))
    return _to_arrays(out)


def load_support_wq(model, langs):
    base = f"results/2026-12-22_support/wq_siblings/{model}.legacy32/"
    out = {}
    for f in git_ls(BITS_COMMIT, base):
        if not f.endswith(".csv"):
            continue
        lang = f.split("ntrexwq_")[-1][:-4]
        if lang not in langs:
            continue
        text = git_show(BITS_COMMIT, f)
        for r in csv.DictReader(io.StringIO(text)):
            if r["scheme"] not in {f"w{L}" for L in LEVELS}:
                continue
            d = out.setdefault(lang, {}).setdefault(r["scheme"], {})
            d[int(r["window"])] = (float(r["n"]), float(r["kl_sum"]))
    return _to_arrays(out)


def load_raw(model, corpus, stage, langs):
    kind = "bits" if stage == "cache" else "wq"
    base = f"results/2026-12-22_req/core_da13/{kind}/{model}.legacy32/"
    prefix = "u" if stage == "cache" else "w"
    out = {}
    for f in git_ls(COL_COMMIT, base):
        if not f.endswith(".csv"):
            continue
        name = f.split("/")[-1][:-4]
        if stage == "cache":
            corp, lang = name.split("_", 1)
            if corp != corpus:
                continue
        else:
            corp = "ntrexwq"
            lang = name.split("ntrexwq_")[-1]
        if lang not in langs:
            continue
        text = git_show(COL_COMMIT, f)
        for r in csv.DictReader(io.StringIO(text)):
            if r["scheme"] not in {f"{prefix}{L}" for L in LEVELS}:
                continue
            d = out.setdefault(lang, {}).setdefault(r["scheme"], {})
            d[int(r["window"])] = (float(r["n"]), float(r["kl_sum"]))
    return _to_arrays(out)


def _to_arrays(raw):
    out = {}
    for lang, by_s in raw.items():
        out[lang] = {}
        for sch, by_w in by_s.items():
            ws = sorted(by_w)
            out[lang][sch] = dict(w=np.array(ws), n=np.array([by_w[w][0] for w in ws]),
                                  kl=np.array([by_w[w][1] for w in ws]))
    return out


def load_model(pair, model, corpus, stage):
    langs = {"eng", pair["lA"], pair["lB"]}
    if stage == "weights":
        if pair["source"] == "support":
            return load_support_wq(model, langs)
        return load_raw(model, "ntrex", "wq", langs)
    if pair["source"] == "support":
        return load_support_windows(model, corpus, "u")
    return load_raw(model, corpus, "cache", langs)


def ci(arr):
    arr = np.asarray(arr, float)
    good = arr[1:][np.isfinite(arr[1:])]
    return dict(point=float(arr[0]), lo=float(np.percentile(good, 2.5)), hi=float(np.percentile(good, 97.5)))


def effect(pair, corpus, stage, b=B, seed=SEED):
    mA, mB, lA, lB = pair["mA"], pair["mB"], pair["lA"], pair["lB"]
    w = {mA: load_model(pair, mA, corpus, stage), mB: load_model(pair, mB, corpus, stage)}
    C = D16.windows_draws(32, b, seed=seed)
    prefix = "u" if stage == "cache" else "w"
    d = D16.delta_point_and_boot(w, [mA, mB], ["eng", lA, lB], C, prefix=prefix)
    eA = d[mB][lA] - d[mA][lA]
    eB = d[mA][lB] - d[mB][lB]
    mean = 0.5 * (eA + eB)
    qA, qB, qM = ci(eA), ci(eB), ci(mean)
    # §15: not-repeated first (hi(mean)<0.12), then repeated (both language lo>0)
    verdict = ("не повторено" if qM["hi"] < 0.12 else
               "повторено" if qA["lo"] > 0 and qB["lo"] > 0 else "невизначено")
    return dict(pair=pair["id"], label=pair["label"], stage=stage, corpus=corpus,
                langA=lA, langB=lB, A=qA, B=qB, mean=qM, verdict=verdict)


def collect(b=B):
    rows = []
    for p in PAIRS:
        for corpus in ("ntrex", "wmt24pp"):
            rows.append(effect(p, corpus, "cache", b=b))
        rows.append(effect(p, "ntrex", "weights", b=b))
    return rows


def rows_to_csv(rows, path):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["pair", "label", "stage", "corpus", "langA", "langB", "mean_point", "mean_lo", "mean_hi",
                    "A_point", "A_lo", "A_hi", "B_point", "B_lo", "B_hi", "verdict"])
        for r in rows:
            w.writerow([r["pair"], r["label"], r["stage"], r["corpus"], r["langA"], r["langB"],
                        r["mean"]["point"], r["mean"]["lo"], r["mean"]["hi"],
                        r["A"]["point"], r["A"]["lo"], r["A"]["hi"],
                        r["B"]["point"], r["B"]["lo"], r["B"]["hi"], r["verdict"]])
