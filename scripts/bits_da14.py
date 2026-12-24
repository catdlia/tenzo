#!/usr/bin/env python3
"""Amendment D-A14: do two adaptations of Mistral-7B to the SAME language (LeoLM and Occiglot, both German) differ as much as two adaptations to different languages? Rule in PLAN.md, section 18, before the numbers.

    python scripts/bits_da14.py             data/{mistral,bielik,leolm,occiglot}-7b.legacy32 -> da14_control.json
    python scripts/bits_da14.py t4          data_t4/{bielik,leolm,occiglot}-7b.legacy32 -> da14_control_t4.json (PLAN.md, section 19: five languages, no base)
    python scripts/bits_da14.py selftest    LeoLM in place of Occiglot must give zero, Bielik must stay shut and give the size of the third pair
"""
import itertools
import json
import sys

import numpy as np

import bits_analyze as A
import bits_da13 as T
import bits_support as B
from bits_weights import sibling_verdict

BASE, POLISH, GERMAN, SECOND = "mistral-7b", "bielik-7b", "leolm-7b", "occiglot-7b"
NOISE = 0.45                                                       # the largest contrast of two untaught languages in the third pair (NTREX): what two models of one base differ by for other reasons
CORPORA = ("ntrex", "wmt24pp")
T4 = ("deu", "pol", "ukr", "tur")                                  # languages on T4 besides English
LS = B.LANGS


def size(m0, m1):
    """Is the effect of the same SIZE with another maker? m0: contrast of the two German models with its interval; m1: point of the third pair. Whether the effect is there at all is the verdict of m2, a separate question."""
    inside = lambda t: -t < m0["lo"] and m0["hi"] < t
    if inside(abs(m1) / 4):
        return "мало"
    if inside(NOISE):
        return "помірно"
    return "сильно" if m0["lo"] > NOISE or m0["hi"] < -NOISE else "не розрізнено"


def worst(v, order):
    """The less favourable of the verdicts of the two corpora."""
    return max(v, key=order.index)


def contrast(D, a, b, x, y):
    """Mean of [x is cheaper in a than in b] and [y is cheaper in b than in a]."""
    return ((D[b][x] - D[a][x]) + (D[a][y] - D[b][y])) / 2


def gates(S):
    for c in CORPORA:
        for m in S[c]:
            if S[c][m] is None or not {"eng", *LS} <= S[c][m].keys():
                return f"no data: {m} {c}"
            for g in S[c][m]:
                k = [S[c][m][g][L][0].sum() for L in T.GRID]
                if not np.isfinite(k).all() or not all(np.diff(k) < 0):
                    return f"KL does not fall with L: {m} {g} {c}"
            why = T.card_gate(m, S[c][m], c)
            if why:
                return why
    nll = lambda m: S["wmt24pp"][m]["deu"][16][2].sum()
    base = nll(BASE) if BASE in S["wmt24pp"] else T.cache_sums(BASE, "wmt24pp", "l4")["deu"][16][2].sum()      # NLL without compression does not depend on the card
    return None if nll(SECOND) < base * (0.999 if T.CARD == "t4" else 1) else "NLL of German is not lower than in the base on WMT24++"


def analyse(S, C, say=print):
    out = {}
    for c in CORPORA:
        D = {m: {x: T.delta(S[c][m], x, C[c], "per_token") for x in LS} for m in S[c]}
        one, two = D[SECOND]["pol"] - D[POLISH]["pol"], D[POLISH]["deu"] - D[SECOND]["deu"]
        q2 = {"pol": A.ci(one), "deu": A.ci(two), "mean": A.ci((one + two) / 2)}
        m0, m1 = contrast(D, GERMAN, SECOND, "pol", "deu"), contrast(D, POLISH, GERMAN, "pol", "deu")
        v2 = sibling_verdict(q2, "pol", "deu")
        three, four = D[GERMAN]["pol"] - D[POLISH]["pol"], D[POLISH]["deu"] - D[GERMAN]["deu"]
        v1 = sibling_verdict({"pol": A.ci(three), "deu": A.ci(four), "mean": A.ci((three + four) / 2)}, "pol", "deu")      # without a third pair on this card there is nothing to compare the size with; m2 is read in any case
        ok = v1 == "повторено"
        r = out[c] = dict(direction=v2, third_pair=v1, size=size(A.ci(m0), float(m1[0])) if ok else "не розрізнено", two_german_models=A.ci(m0), polish_against_leolm=A.ci(m1), polish_against_occiglot=q2, share_of_the_effect=float(m0[0] / m1[0]) if ok else None)
        ln = {m: {x: T.half_log(S[c][m], x, C[c], "per_token") for x in ("pol", "deu")} for m in D}
        r["without_english"] = {k: {"pol": A.ci(ln[b]["pol"] - ln[a]["pol"]), "deu": A.ci(ln[a]["deu"] - ln[b]["deu"])} for k, (a, b) in {"Polish and LeoLM": (POLISH, GERMAN), "Polish and Occiglot": (POLISH, SECOND), "two German": (GERMAN, SECOND)}.items()}
        gain = lambda m: {x: D[BASE][x] - D[m][x] for x in LS}
        own = (GERMAN, SECOND) if BASE in D else ()                    # no base on T4: these two are not measured there
        r["german_gain_beyond_other_languages"] = {m: A.ci(g["deu"] - np.mean([g[x] for x in LS if x != "deu"], 0)) for m, g in ((m, gain(m)) for m in own)}      # measure of D2, no Bielik in it
        r["german_difference"] = A.ci(D[GERMAN]["deu"] - D[SECOND]["deu"])
        r["german_against_base"] = {m: A.ci(D[BASE]["deu"] - D[m]["deu"]) for m in own}
        r["all_pairs_of_languages"] = {k: sorted((abs(float(contrast(D, a, b, x, y)[0])), f"{x}-{y}") for x, y in itertools.combinations(LS, 2))[::-1] for k, (a, b) in {"two German": (GERMAN, SECOND), "Polish and LeoLM": (POLISH, GERMAN), "Polish and Occiglot": (POLISH, SECOND)}.items()}
        r["deltas"] = {m: {x: A.ci(v) for x, v in d.items()} for m, d in D.items()}
        r["profile_r"] = {k: float(np.corrcoef([D[a][x][0] for x in LS], [D[b][x][0] for x in LS])[0, 1]) for k, (a, b) in {"two German": (GERMAN, SECOND), "Polish and LeoLM": (POLISH, GERMAN)}.items()}
        say(f"{c}: direction (Bielik against Occiglot) {v2}; size: {r['size']} | two German models {T.show(r['two_german_models'])}, {'no share' if r['share_of_the_effect'] is None else format(r['share_of_the_effect'], '.0%')} of the third pair ({r['third_pair']}) {T.show(r['polish_against_leolm'])} | Bielik against Occiglot: {v2}", {k: T.show(q) for k, q in q2.items()})
        say("    German, LeoLM - Occiglot", T.show(r["german_difference"]), "| cheaper than in the base", {m: T.show(q) for m, q in r["german_against_base"].items()}, "| r of the seven surcharges", {k: round(v, 2) for k, v in r["profile_r"].items()})
        say("    German beyond the other languages, against the base", {m: T.show(q) for m, q in r["german_gain_beyond_other_languages"].items()}, "| without the English anchor", {k: {x: T.show(q) for x, q in v.items()} for k, v in r["without_english"].items()})
        say("    largest contrasts of any two languages", {k: [(f"{a:.2f}", n) for a, n in v[:3]] for k, v in r["all_pairs_of_languages"].items()})
        say("    surcharges", {m: {x: round(float(v[0]), 2) for x, v in d.items()} for m, d in D.items()})
    out["direction"] = worst([out[c]["direction"] for c in CORPORA], ["повторено", "невизначено", "не повторено"])
    out["size"] = worst([out[c]["size"] for c in CORPORA], ["мало", "помірно", "не розрізнено", "сильно"])
    g = {m: out["ntrex"]["deltas"][m]["deu"]["point"] - out["wmt24pp"]["deltas"][m]["deu"]["point"] for m in out["ntrex"]["deltas"]}
    out["german_ntrex_minus_wmt24pp"] = g                              # Occiglot was taught on WMT19 pairs and NTREX is made from the WMT19 test: when German is much cheaper on NTREX, WMT24++ is the one to believe
    say("both corpora, the less favourable:", out["direction"], "|", out["size"], "| German surcharge, NTREX minus WMT24++", {m: round(v, 2) for m, v in g.items()})
    return out


def load(names):
    rng = np.random.default_rng(B.SEED)
    A.draws(rng)
    C = dict(ntrex=A.draws(rng), wmt24pp=A.draws(rng))
    return {c: {m: T.cache_sums(m, c) for m in names} for c in CORPORA}, C


def on_t4():
    global LS
    T.CARD, LS = "t4", T4
    S, C = load((POLISH, GERMAN, SECOND))
    why = gates(S)
    print("gates:", why or "passed")
    if why:
        return dict(verdict="не виміряно", reason=why)
    R, old = analyse(S, C), json.loads((B.OUT / "cache_siblings.json").read_text())
    R["third_pair_l4"] = {c: old[f"7b {c}"]["mean"] for c in CORPORA}      # the same pair on the other card, beside; it enters no difference
    print("third pair, T4 beside L4", {c: (T.show(R[c]["polish_against_leolm"]), T.show(R["third_pair_l4"][c])) for c in CORPORA})
    return R


def selftest():
    S, C = load((BASE, POLISH, GERMAN))
    quiet = lambda *a: None
    put = lambda m: {c: {**S[c], SECOND: S[c][m]} for c in CORPORA}
    r = analyse(put(GERMAN), C, quiet)
    assert gates(put(GERMAN)) is None and (r["direction"], r["size"]) == ("повторено", "мало") and r["ntrex"]["two_german_models"]["point"] == 0
    old = json.loads((B.OUT / "cache_siblings.json").read_text())
    assert all(abs(r[c]["polish_against_leolm"]["point"] - old[f"7b {c}"]["mean"]["point"]) < 1e-9 for c in CORPORA)
    assert "NLL" not in str(gates(put(GERMAN))) and gates({c: {**S[c], SECOND: None} for c in CORPORA}).startswith("no data") and "NLL" in gates(put(BASE))
    q = analyse(put(POLISH), C, quiet)
    assert q["size"] == "сильно" and q["direction"] == "не повторено" and abs(q["ntrex"]["share_of_the_effect"] + 1) < 1e-9
    D = {m: {x: T.delta(S["ntrex"][m], x, C["ntrex"], "per_token") for x in B.LANGS} for m in (POLISH, GERMAN)}
    f = lambda p, w=0.06: dict(point=p, lo=p - w, hi=p + w)
    assert [size(f(v), 1.0) for v in (0.1, 0.3, -0.3, 0.42, 0.55, -0.55)] == ["мало", "помірно", "помірно", "не розрізнено", "сильно", "сильно"]
    un = [x for x in B.LANGS if x not in ("pol", "deu")]
    print("selftest passed; largest contrast of two untaught languages in the third pair", {c: round(max(abs(float(contrast({m: {x: T.delta(S[c][m], x, C[c], 'per_token') for x in un} for m in (POLISH, GERMAN)}, POLISH, GERMAN, x, y)[0])) for x, y in itertools.combinations(un, 2)), 3) for c in CORPORA},
          "| half-width of the interval", round((r["ntrex"]["polish_against_leolm"]["hi"] - r["ntrex"]["polish_against_leolm"]["lo"]) / 2, 3))


if __name__ == "__main__":
    if sys.argv[1:] == ["selftest"]:
        selftest()
    elif sys.argv[1:] == ["t4"]:
        (B.OUT / "da14_control_t4.json").write_text(json.dumps(on_t4(), indent=1, ensure_ascii=False) + "\n")
    else:
        S, C = load((BASE, POLISH, GERMAN, SECOND))
        why = gates(S)
        print("gates:", why or "passed")
        R = dict(verdict="не виміряно", reason=why) if why else analyse(S, C)
        (B.OUT / "da14_control.json").write_text(json.dumps(R, indent=1, ensure_ascii=False) + "\n")
