#!/usr/bin/env python3
"""Amendment D-A11: is a language dearer than English also when the English text is the translation?

    python scripts/bits_direction.py DIR         DIR/<model>.<regime>/{revces,...}_{lang}.csv of bits_measure.py --stage wmtrev; writes direction.{csv,json}
    python scripts/bits_direction.py power [same_text]  how often each verdict comes out for a known share of the surcharge
Written before any number of this study.
"""
import csv
import json
import pathlib
import sys

import numpy as np

import bits_analyze as A
import bits_gguf as F
import bits_support as B
from bits_measure import DIRECTION

GRID = (8, 11, 16, 23, 32, 64)
REV = {x[0]: c for c, x in DIRECTION if c.startswith("rev")}           # {language: its corpus}
FWD = ("ces", "deu", "tur")
X = tuple(REV)
SIX = F.SIX
SEED = B.SEED + 11


def verdict(level, over_half, inside):
    """level: mean surcharge when English is the translation; over_half: that minus half of the NTREX surcharge of the same models and languages;
    inside: English original minus English translated inside WMT18. The corpora also differ in year, outlets and topics, so the word "direction" needs that contrast above zero.
    If a translation costs the same extra t on either side, NTREX shows l + t and this study l - t: zero here still leaves half of the surcharge to the language, a negative value leaves less than half."""
    cause = "" if inside["lo"] > 0 else " (що це через мову оригіналу, не встановлено)"
    if level["hi"] < 0:
        return "здебільшого мова оригіналу" if not cause else "доплати на цих корпусах немає" + cause
    if level["lo"] > 0 and over_half["lo"] > 0:
        return "лишається"
    if over_half["hi"] < 0:
        return "слабшає більш ніж удвічі" + (", знак лишається" if level["lo"] > 0 else ", знак не встановлено") + cause
    return "невизначено" + (", знак лишається" if level["lo"] > 0 else "")


def summarize(rev, ntrex, fwd, rev18):
    """Each: [models, draws], means over languages inside a model; models are redrawn first, windows second. Draw 0 is the point."""
    n, nd = rev.shape
    pick = np.random.default_rng(SEED).integers(0, n, (nd - 1, n))
    f = lambda v: A.ci(np.r_[v[:, 0].mean(), v[pick, np.arange(1, nd)[:, None]].mean(-1)])
    o = dict(surcharge_when_english_is_the_translation=f(rev), surcharge_ntrex=f(ntrex), rev_minus_half_of_ntrex=f(rev - ntrex / 2), rev_minus_ntrex=f(rev - ntrex), wmt18_english_original=f(fwd), wmt18_english_translated=f(rev18), direction_effect_wmt18=f(fwd - rev18),
             rev18_minus_half_of_fwd18=f(rev18 - fwd / 2), wmt18_language_part=f((fwd + rev18) / 2), wmt18_translation_part=f((fwd - rev18) / 2))
    return dict(verdict=verdict(o["surcharge_when_english_is_the_translation"], o["rev_minus_half_of_ntrex"], o["direction_effect_wmt18"]), **o)


def sums(d, corpus, x):
    w = {}
    for r in csv.DictReader(open(d / f"{corpus}_{x}.csv")):
        w.setdefault(r["scheme"], {})[int(r["window"])] = float(r["kl_sum"]), int(r["n"]), -float(r["lp_fp_sum"])
    out = {L: np.array([w[f"u{L}"][i] for i in range(32)]).T for L in GRID}
    k = [out[L][0].sum() for L in GRID]
    assert np.isfinite(k).all() and all(np.diff(k) < 0), ("gate: KL must fall with L", d.name, corpus, x)
    return out


def delta(S, E, C, same_text):
    """Extra bits at equal KL per token, or at equal KL of the whole parallel window."""
    k = lambda s: np.log(np.stack([(C @ s[L][0]) / (1 if same_text else C @ s[L][1]) for L in GRID], -1))
    return np.clip(A.b_at(np.exp(k(E)[:, 2]), np.log2(GRID), k(S))[0] - 4, -1, 2)


def cache_delta(m, c, x, C, same_text):
    return B.delta16(m, c, x, C, per_text=same_text)[0]


def analyse(dirs, ms, old, C, chars, same_text):
    rows, T = [], {k: {} for k in ("rev", "ntrex", "fwd")}
    unit = "same_text" if same_text else "per_token"
    for m in ms:
        for c, xs in DIRECTION:
            e = sums(dirs[m], c, "eng")
            for x in xs:
                s, kind = sums(dirs[m], c, x), "rev" if c.startswith("rev") else "fwd"
                T[kind].setdefault(m, {})[x] = d = delta(s, e, C[c], same_text)
                ln = lambda i: np.log(s[16][i].sum() / sum(chars[c][x])) - np.log(e[16][i].sum() / sum(chars[c]["eng"]))
                q = A.ci(d)
                rows.append([unit, m, old[m].family, c, x, *(f"{q[i]:.4f}" for i in ("point", "lo", "hi")), f"{ln(2):.4f}", f"{ln(1):.4f}"])
        T["ntrex"][m] = {x: cache_delta(old[m], "ntrex", x, C["ntrex"], same_text) for x in X}
        for x in X:
            q = A.ci(T["ntrex"][m][x])
            rows.append([unit, m, old[m].family, "ntrex", x, *(f"{q[i]:.4f}" for i in ("point", "lo", "hi")), "", ""])
    M = lambda k, xs: np.stack([np.mean([T[k][m][x] for x in xs], 0) for m in ms])
    V = summarize(M("rev", X), M("ntrex", X), M("fwd", FWD), M("rev", FWD))
    if len(ms) < 6:
        V["verdict"] = f"вердикту немає: {len(ms)} моделей із 6"
    V.update(by_language={x: {k: A.ci(np.mean([T[k][m][x] for m in ms], 0)) for k in T if x in T[k][ms[0]]} for x in X},
             by_model={m: {k: float(np.mean([v[0] for v in T[k][m].values()])) for k in T} for m in ms},
             without_language={x: summarize(M("rev", [y for y in X if y != x]), M("ntrex", [y for y in X if y != x]), M("fwd", FWD), M("rev", FWD))["verdict"] for x in X})
    return V, rows


def main(root):
    rng = np.random.default_rng(SEED)
    C = {c: A.draws(rng) for c, _ in DIRECTION}
    C["ntrex"] = F.windows()
    chars = json.loads((B.OUT / "wmtrev/ids_meta.json").read_text())["chars"]
    dirs = {m: next(iter(pathlib.Path(root).glob(f"{m}.*")), None) for m in SIX}
    ms = [m for m in SIX if dirs[m]]
    old, out, rows = F.cache_models(ms), dict(models=ms), []
    show = lambda q: "{point:+.3f} [{lo:+.3f}, {hi:+.3f}]".format(**q)
    for name, same in (("same_text", True), ("per_token", False)):         # two verdicts: the headline of the paper, and what remains beyond the token count
        V, r = analyse(dirs, ms, old, C, chars, same)
        out[name], rows = V, rows + r
        print(f"== {name}: models {len(ms)} | verdict: {V['verdict']}")
        for k, q in V.items():
            if isinstance(q, dict) and "point" in q:
                print(f"  {k}: {show(q)}")
        print("  by language", {x: {k: show(q) for k, q in d.items()} for x, d in V["by_language"].items()}, "\n  by model", V["by_model"], "\n  without a language", V["without_language"])
    A.write_csv(B.OUT / "direction.csv", ["unit", "model", "family", "corpus", "lang", "delta", "lo", "hi", "ln_nll_per_char_vs_eng", "ln_tokens_per_char_vs_eng"], rows)
    (B.OUT / "direction.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")


def power(same_text, runs=300, nd=401):
    """Truth: the NTREX surcharges of the six models times `share`; every cell of a new corpus moves by sd `jitter`, the real spread between NTREX and WMT24++; noise of windows as in NTREX, the English side included."""
    C, ms = F.windows()[:nd], F.cache_models(SIX)
    P = np.stack([[cache_delta(ms[m], "ntrex", x, C, same_text) for x in X] for m in SIX])                 # [models, languages, draws]
    dev = P[:, :, 1:] - P[:, :, 1:].mean(-1, keepdims=True)
    cm = F.cache_models(B_BOTH)
    both = [m for m in B_BOTH if all(("wmt24pp", "a", x, "", "u16") in cm[m].S for x in ("eng", *X))]
    D = np.array([[cache_delta(cm[m], "ntrex", x, C[:1], same_text)[0] - cache_delta(cm[m], "wmt24pp", x, C[:1], same_text)[0] for x in X] for m in both])
    own, shared = (D - D.mean(1, keepdims=True)).std(ddof=1), D.mean(1).std(ddof=1)
    print("both corpora:", both)
    print("NTREX surcharge by model", dict(zip(SIX, P[:, :, 0].mean(1).round(2))), f"mean {P[:, :, 0].mean():.3f} | window noise of a cell {dev.std():.3f} | between corpora: a cell {own:.3f}, a model {shared:.3f}")
    rng = np.random.default_rng(1)
    i3 = [X.index(x) for x in FWD]

    def corpus(truth):
        """Point and bootstrap draws of a corpus measured with its own windows."""
        obs = truth + np.stack([dev[:, j, rng.integers(0, nd - 1)] for j in range(len(X))], 1)
        boot = np.stack([dev[:, j][:, rng.permutation(nd - 1)] for j in range(len(X))], 1)
        return np.concatenate([obs[:, :, None], obs[:, :, None] + boot], -1)
    for share in (1.0, 0.8, 0.65, 0.5, 0.3, 0.0, -0.3, -0.6, -1.0):
        n, lev, dire = {}, [], 0
        for _ in range(runs):
            t = P[:, :, 0]
            move = lambda: rng.normal(size=t.shape) * own + rng.normal(size=(6, 1)) * shared
            a, b, f = corpus(share * t + move()), corpus(t), corpus(t + move())
            V = summarize(a.mean(1), b.mean(1), f[:, i3].mean(1), a[:, i3].mean(1))
            n[V["verdict"]] = n.get(V["verdict"], 0) + 1
            q = V["surcharge_when_english_is_the_translation"]
            lev.append(q["hi"] - q["lo"])
            dire += V["direction_effect_wmt18"]["lo"] > 0
        print(f"share {share}: ", {k: round(v / runs, 2) for k, v in sorted(n.items())}, f"| width of the interval {np.mean(lev):.2f} | direction effect seen inside WMT18 {dire / runs:.2f}")


B_BOTH = ("tinyllama-1.1b", "gemma-2-2b-it", "gemma-3-4b-it", "mistral-7b", "llama-3.1-8b", "bggpt-2.6b", "mamaylm-4b", "bggpt-4b")

if __name__ == "__main__":
    power(sys.argv[2:] == ["same_text"]) if sys.argv[1] == "power" else main(sys.argv[1])
