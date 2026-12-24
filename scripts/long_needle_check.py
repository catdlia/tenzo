#!/usr/bin/env python3
"""Second computation of part 2, sharing no code with long_needle.py / long_needle_analyze.py: answers are decoded and scored again from the raw ids with an own scorer, the
interval is a cluster-robust normal one (contexts as clusters) instead of the bootstrap.

    python scripts/long_needle_check.py --dirs DIR/<model>.main.<tokens> ... --tok MODEL=tokenizer.json ... --cond q4_0 [--mk-only MODEL,...]
"""
import argparse
import csv
import json
import pathlib
import re
import unicodedata

import numpy as np

NONE = {"en": ("none",), "pl": ("brak",), "uk": ("немає", "Нема", "нема"), "cs": ("žádné", "žádná")}


def right(lang, gold, text):
    """1 when the answer holds exactly the gold numbers (numbers of two and more digits count) and no 'none' word of the authors' list."""
    t = unicodedata.normalize("NFKC", text)
    return int(not any(w in t for w in NONE[lang]) and {int(x) for x in re.findall(r"\d{2,}", t)} == set(gold) and bool(gold))


def main():
    from tokenizers import Tokenizer
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="+", required=True)
    ap.add_argument("--tok", nargs="+", required=True)
    ap.add_argument("--cond", default="q4_0")
    ap.add_argument("--mk-only", default="")
    a = ap.parse_args()
    toks = {k: Tokenizer.from_file(v) for k, v in (x.split("=", 1) for x in a.tok)}
    D, groups = {}, {}
    for d in map(pathlib.Path, a.dirs):                                                # languages of one model may be split over directories
        groups.setdefault(d.name.split(".main")[0].split(".screen")[0], []).append(d)
    for m, dirs in groups.items():
        official = {(r["run"], r["context"], r["question"]): int(r["official"]) for d in dirs for r in csv.DictReader(open(d / "scores.csv"))}
        differ = n = 0
        for l in NONE:
            for c in ("f16", a.cond):
                d, = [d for d in dirs if (d / f"raw/{l}_{c}.tsv").exists()]
                key = {x["id"]: x["gold"] for x in json.loads((d / f"{l}.key.json").read_text())["contexts"]}
                for r in csv.DictReader(open(d / f"raw/{l}_{c}.tsv"), delimiter="\t"):
                    i, q = int(r["context"]), int(r["question"])
                    if q < 5:
                        ok = right(l, key[i][q], toks[m].decode([int(x) for x in r["ids"].split()]))
                        D[m, l, c, i, q] = ok
                        n += 1
                        differ += ok != official[f"{l}_{c}", r["context"], r["question"]]
        print(m, "answers", n, "scored differently from the authors' evaluator", differ)
    ms, ids = sorted({k[0] for k in D}), sorted({k[3] for k in D})
    mk = set(a.mk_only.split(","))

    def per_context(m, l, c, i):
        k = sum(D[m, l, c, i, q] for q in range(4)) / 4
        return k if m in mk else (k + D[m, l, c, i, 4]) / 2
    drop = np.array([[[per_context(m, l, "f16", i) - per_context(m, l, a.cond, i) for i in ids] for l in NONE] for m in ms])     # model, language, context
    lang = list(NONE)
    w = {"L3 change": -drop.mean((0, 1)), "L4 Slavic - EN": (drop[:, [lang.index(x) for x in ("pl", "uk", "cs")]].mean(1) - drop[:, 0]).mean(0)}
    for k, v in w.items():
        se = v.std(ddof=1) / np.sqrt(len(v))
        print(f"{k}: {v.mean():+.4f} [{v.mean() - 1.96 * se:+.4f}, {v.mean() + 1.96 * se:+.4f}]")


if __name__ == "__main__":
    main()
