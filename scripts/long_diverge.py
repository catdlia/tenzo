#!/usr/bin/env python3
"""First character where a greedy answer leaves the answer without compression (results/2026-12-22_long/PLAN.md, part 3, amendment L-A2).

    python scripts/long_diverge.py make  --ntrex DIR --tokenizer DIR --lang uk --out uk.txt          # one context = one NTREX document + the same request
    python scripts/long_diverge.py score --tokenizer DIR --tsv uk_f16.tsv uk_q4_0.tsv ... --out div.csv
    python scripts/long_diverge.py analyze div.csv ... --out part3.json                               # one div.csv per model
    python scripts/long_diverge.py selftest
"""
import argparse
import csv
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import long_windows as lw  # noqa: E402

LANG = dict(en="eng", uk="ukr", pl="pol", cs="ces")
ASK = dict(en="Read the news article below and retell its content in your own words in five sentences. Answer in English.\n\n{t}",
           uk="Прочитай новинну статтю нижче й перекажи її зміст своїми словами п'ятьма реченнями. Відповідай українською.\n\n{t}",
           pl="Przeczytaj poniższy artykuł prasowy i opowiedz jego treść własnymi słowami w pięciu zdaniach. Odpowiedz po polsku.\n\n{t}",
           cs="Přečti si následující novinový článek a převyprávěj jeho obsah vlastními slovy v pěti větách. Odpověz česky.\n\n{t}")
CAP = 300          # characters: the restricted mean of the first difference
MIN_SEG, N_DOC = 10, 80
OTHERS = ("uk", "pl", "cs")


def docs(doc):
    """The first N_DOC documents with at least MIN_SEG segments, in corpus order; at most the first 25 segments of each."""
    out, a = [], 0
    for i in range(1, len(doc) + 1):
        if i == len(doc) or doc[i] != doc[a]:
            if i - a >= MIN_SEG:
                out.append((a, min(i, a + 25)))
            a = i
    return out[:N_DOC]


def make(a):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    lines, doc = lw.load(a.ntrex, download=True)
    L, rows = lines[LANG[a.lang]], []
    for n, (x, y) in enumerate(docs(doc)):
        s = tok.apply_chat_template([{"role": "user", "content": ASK[a.lang].format(t=" ".join(L[x:y]))}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        ids = tok.encode(s, add_special_tokens=False)
        rows += [f"C {n} " + " ".join(map(str, ids[:-4])), "Q 0 " + " ".join(map(str, ids[-4:]))]
    pathlib.Path(a.out).write_text("\n".join(rows) + "\n")
    print(a.lang, "documents", len(rows) // 2)


def first_diff(a, b):
    n = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    return None if n == len(a) == len(b) else n


def score(a):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    R = {}
    for t in a.tsv:
        lang, cond = pathlib.Path(t).stem.split("_", 1)
        for r in csv.DictReader(open(t), delimiter="\t"):
            ids = r["ids"].split()
            R[lang, cond, int(r["context"])] = (ids, tok.decode([int(x) for x in ids], skip_special_tokens=True).strip())
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["lang", "cond", "doc", "first_char", "first_token", "chars_f16", "tokens_f16"])
        for (lang, cond, d), (ids, txt) in sorted(R.items()):
            if cond != "f16":
                i0, t0 = R[lang, "f16", d]
                c, k = first_diff(t0, txt), first_diff(i0, ids)
                w.writerow([lang, cond, d, "" if c is None else c, "" if k is None else k, len(t0), len(i0)])


def analyze_rows(M, cap=CAP, nb=10000, seed=0):
    """M: {model: rows}. D = restricted mean of the first different character: UK, PL, CS on average minus EN, in percent of EN; documents are resampled."""
    X = {}
    for m, rows in M.items():
        for r in rows:
            c = float(r["first_char"]) if r["first_char"] != "" else np.inf
            X.setdefault((m, r["cond"], r["lang"]), {})[int(r["doc"])] = min(c, cap)
    n = {len(v) for v in X.values()}
    assert len(n) == 1, n
    n = n.pop()
    idx = np.concatenate([np.arange(n)[None], np.random.default_rng(seed).integers(0, n, (nb, n))])
    out = {}
    for c in sorted({k[1] for k in X}):
        mean = {(m, l): np.array([X[m, c, l][d] for d in sorted(X[m, c, l])])[idx].mean(1) for m in M for l in LANG}
        q = lambda v: [float(v[0]), *map(float, np.percentile(v[1:], [2.5, 97.5]))]
        rel = np.mean([np.mean([mean[m, l] for l in OTHERS], 0) / mean[m, "en"] - 1 for m in M], 0)
        r = q(rel)
        out[c] = dict(relative=r, chars={l: q(np.mean([mean[m, l] for m in M], 0)) for l in LANG}, by_model={m: {l: float(mean[m, l][0]) for l in LANG} for m in M},
                      never_differs={l: float(np.mean([np.mean([x >= cap for x in X[m, c, l].values()]) for m in M])) for l in LANG},
                      rule="confirmed" if r[2] < 0 and r[0] <= -0.10 else "less than 10 % earlier" if r[1] > -0.10 else "undetermined")
    return out


def analyze(a):
    r = analyze_rows({pathlib.Path(p).parent.name: list(csv.DictReader(open(p))) for p in a.csv})
    if a.out:
        pathlib.Path(a.out).write_text(json.dumps(r, indent=1) + "\n")
    print(json.dumps(r, indent=1))


def selftest(a):
    assert first_diff("abc", "abd") == 2 and first_diff("abc", "abc") is None and first_diff("ab", "abc") == 2
    rng = np.random.default_rng(0)
    def rows(scale):
        return [dict(lang=l, cond="q4_0", doc=d, first_char=str(int(rng.exponential(scale[l == "en"])))) for l in LANG for d in range(80)]
    assert analyze_rows({m: rows((60, 120)) for m in "ab"})["q4_0"]["rule"] == "confirmed"
    assert analyze_rows({m: rows((900, 120)) for m in "ab"})["q4_0"]["rule"] == "less than 10 % earlier"
    d = docs([i // 12 for i in range(1997)])
    assert len(d) == N_DOC and all(y - x == 12 for x, y in d)
    print("selftest ok")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("make", "score", "analyze", "selftest"))
    ap.add_argument("csv", nargs="*")
    ap.add_argument("--ntrex", default="/tmp/ntrex")
    ap.add_argument("--tokenizer")
    ap.add_argument("--lang", choices=list(LANG))
    ap.add_argument("--tsv", nargs="*")
    ap.add_argument("--out")
    a = ap.parse_args()
    dict(make=make, score=score, analyze=analyze, selftest=selftest)[a.cmd](a)


if __name__ == "__main__":
    main()
