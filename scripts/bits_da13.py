#!/usr/bin/env python3
"""Amendment D-A13: the fourth base of the siblings (Llama-2-7B: Qra-7B, LeoLM) and the third language on Mistral-7B (BgGPT-7B). Rules in PLAN.md, section 17, before the numbers.

    python scripts/bits_da13.py cache           data/<model>.legacy32 -> da13_cache.json
    python scripts/bits_da13.py cache t4        the same from data_t4 (PLAN.md, section 19: everything measured on T4 x2) -> da13_cache_t4.json; never mixed with L4
    python scripts/bits_da13.py weights DIR     DIR/<model>.legacy32/ntrexwq_<lang>.csv -> da13_weights.json
    python scripts/bits_da13.py selftest        the published third pair must come out of this code; how small an effect the rule can see
"""
import csv
import json
import math
import pathlib
import sys

import numpy as np

import bits_analyze as A
import bits_support as B
from bits_weights import GRID, sibling_verdict

# pair: (model, sibling, language of the model, language of the sibling, base, unit of the verdict). BgGPT-7B has 6000 more Cyrillic pieces, so KL per token cannot be compared there
PAIRS = {"llama2": ("qra-7b", "leolm-llama2-7b", "pol", "deu", "llama-2-7b", "per_token"),
         "mistral bul/pol": ("bggpt-7b", "bielik-7b", "bul", "pol", "mistral-7b", "same_text"),
         "mistral bul/deu": ("bggpt-7b", "leolm-7b", "bul", "deu", "mistral-7b", "same_text")}
THIRD = {"mistral pol/deu": ("bielik-7b", "leolm-7b", "pol", "deu", "mistral-7b", "per_token")}
DATA = {"l4": B.OUT / "data", "t4": B.OUT / "data_t4"}
CARD = "l4"                                                          # one card for one comparison
SCH = {"cache": "u", "weights": "w"}
show = lambda q: "{point:+.3f} [{lo:+.3f}, {hi:+.3f}]".format(**q)


def cache_sums(name, corpus, card=None):
    """{lang: {L: [kl, n, nll] by window}}"""
    d = DATA[card or CARD] / f"{name}.legacy32"
    if not d.is_dir():
        return None
    S, i = A.Model(d).S, [A.SUMS.index(k) for k in ("kl", "n", "nfp")]
    out = {x: {L: S[corpus, "a", x, "", f"u{L}"][i] for L in GRID} for x in ("eng", *B.LANGS) if (corpus, "a", x, "", "u16") in S}
    return out if "eng" in out else None


def weight_sums(name, root):
    out = {}
    for p in sorted(pathlib.Path(root).glob(f"{name}.*/ntrexwq_*.csv")):
        w = {}
        for r in csv.DictReader(open(p)):
            w.setdefault(int(r["scheme"][1:]), {})[int(r["window"])] = float(r["kl_sum"]), int(r["n"]), -float(r["lp_fp_sum"])
        out[p.stem.split("_")[1]] = {L: np.array([w[L][i] for i in range(32)]).T for L in GRID}
    return out if "eng" in out else None


def logkl(s, C, unit):
    return np.log(np.stack([(C @ s[L][0]) / (1 if unit == "same_text" else C @ s[L][1]) for L in GRID], -1))


def delta(S, x, C, unit):
    return np.clip(A.b_at(np.exp(logkl(S["eng"], C, unit)[:, GRID.index(16)]), np.log2(GRID), logkl(S[x], C, unit))[0] - 4, -1, 2)


def half_log(S, x, C, unit):
    return 0.5 / math.log(2) * logkl(S[x], C, unit)[:, GRID.index(16)]


def card_gate(name, s, corpus):
    """T4 only: a model that L4 has measured must show the same tokens and, without compression, the same NLL. None when it does or when L4 has no such model."""
    old = cache_sums(name, corpus, "l4") if CARD == "t4" else None
    for g in old or ():
        if g in s:
            if not np.array_equal(s[g][16][1], old[g][16][1]):
                return f"tokens differ from the L4 run: {name} {g} {corpus}"
            if not abs(s[g][16][2].sum() / old[g][16][2].sum() - 1) <= 1e-3:
                return f"NLL without compression differs from the L4 run by more than 0.1 %: {name} {g} {corpus}"
    return None


def gates(S, spec, corpus, kind):
    """Reason why a pair may not be opened, or None. Prints and returns no number of the study."""
    a, b, x, y, base, _ = spec
    if any(S.get(m) is None or not {x, y} <= S[m].keys() for m in (a, b)):
        return "no data"
    for m in (a, b, base):
        for g in S.get(m) or ():
            k = [S[m][g][L][0].sum() for L in GRID]
            if any(S[m][g][L].shape[1] != 32 for L in GRID) or not np.isfinite(k).all() or not all(np.diff(k) < 0):
                return f"KL does not fall with L or is not finite: {m} {g}"
    if kind == "cache":
        for m in (a, b, base):
            why = card_gate(m, S[m], corpus) if S.get(m) is not None else None
            if why:
                return why
    # only WMT24++: windows 0-22 of the Polish NTREX hold 626 no-break spaces, which raise the NLL of models taught on cleaned text (Bielik 1.15 there, 0.89 on WMT24++)
    if kind == "cache" and corpus == "wmt24pp":
        ref = S.get(base) or (cache_sums(base, corpus, "l4") if CARD == "t4" else None)               # the NLL without compression does not depend on the card (1e-5); no KL is taken from there
        if ref is None or not {x, y} <= ref.keys():
            return "the base is not measured, so the NLL gate is open"
        nll = lambda m, g: S[m][g][16][2].sum()                                              # whole windows, so another tokenizer does not matter
        bad = [f"{m} {g}" for m, g in ((a, x), (b, y)) if not nll(m, g) < ref[g][16][2].sum() * (0.999 if CARD == "t4" else 1)]
        if bad:
            return f"NLL of the taught language is not lower than in the base: {bad}"
    return None


def pair(S, C, spec):
    a, b, x, y, base, unit = spec
    r = {}
    for u in ("per_token", "same_text"):
        one, two = delta(S[b], x, C, u) - delta(S[a], x, C, u), delta(S[a], y, C, u) - delta(S[b], y, C, u)
        r[u] = {x: A.ci(one), y: A.ci(two), "mean": A.ci((one + two) / 2)}
    v = sibling_verdict(r[unit], x, y)
    if unit == "same_text" and v == "повторено" and r["per_token"][x]["lo"] <= 0:      # the new pieces alone give 0.28-0.31 bits, so the taught language must also gain per token
        v = "невизначено (на той самий текст є, на токен не встановлено: словник чи навчання)"
    out = dict(models=[a, b], unit=unit, verdict=v, **r)
    raw = {x: half_log(S[b], x, C, unit) - half_log(S[a], x, C, unit), y: half_log(S[a], y, C, unit) - half_log(S[b], y, C, unit)}
    out["without_english"] = dict({g: A.ci(q) for g, q in raw.items()}, mean=A.ci((raw[x] + raw[y]) / 2))          # 1/2 log2 of the ratio of the KL of the two models at L=16
    out["tokens_bits"] = {g: 0.5 * math.log2(S[b][g][16][1].sum() / S[a][g][16][1].sum()) for g in (x, y)}       # part of the same-text effect that is only the number of tokens
    out["untaught"] = {g: A.ci(delta(S[b], g, C, unit) - delta(S[a], g, C, unit)) for g in S[a] if g in S[b] and g not in ("eng", x, y)}
    if S.get(base) is not None and {x, y} <= S[base].keys():
        fall = {g: delta(S[base], g, C, unit) - delta(S[m], g, C, unit) for m, g in ((a, x), (b, y))}
        own = sum(half_log(S[base], g, C, unit) - half_log(S[m], g, C, unit) for m, g in ((a, x), (b, y))) / 2
        rise = sum(half_log(S[m], g, C, unit) - half_log(S[base], g, C, unit) for m, g in ((b, x), (a, y))) / 2
        q = A.ci(rise - own)
        out["against_base"] = dict({g: dict(A.ci(v), verdict="подешевшала" if A.ci(v)["lo"] > 0 else "подорожчала" if A.ci(v)["hi"] < 0 else "не встановлено") for g, v in fall.items()}, own_language_cheaper=A.ci(own), same_language_dearer_in_the_sibling=A.ci(rise),
                                   difference=q, mostly="подорожчання в «браті»" if q["lo"] > 0 else "здешевлення навченої мови" if q["hi"] < 0 else "не встановлено")
        nll = lambda m, g: float(S[m][g][16][2].sum())                                       # NLL of the whole windows, so another tokenizer does not matter
        out["gate_taught"] = {f"{m} {g}": nll(m, g) / nll(base, g) for m, g in ((a, x), (b, y))}
    return out


def run(kind, pairs, root=None):
    rng = np.random.default_rng(B.SEED)
    A.draws(rng)
    C = dict(ntrex=A.draws(rng), wmt24pp=A.draws(rng))
    corpora = ("ntrex", "wmt24pp") if kind == "cache" else ("ntrex",)
    S = {c: {m: cache_sums(m, c) if kind == "cache" else weight_sums(m, root) for m in {m for p in pairs.values() for m in (p[0], p[1], p[4])}} for c in corpora}
    shut = {n: [f"{c}: {g}" for c in corpora for g in [gates(S[c], p, c, kind)] if g] for n, p in pairs.items()}          # every gate of every corpus before the first number
    out = {}
    for n, why in shut.items():
        print("gates", n, why or "passed")
        if why:
            out[n] = dict(verdict="не виміряно", reason=why)
    for corpus in corpora:
        for name, spec in pairs.items():
            if shut[name]:
                continue
            r = out[f"{corpus} | {name}"] = pair(S[corpus], C[corpus], spec)
            print(f"{corpus} | {name}: {r['verdict']} ({r['unit']})")
            for u in ("per_token", "same_text", "without_english"):
                print("   ", u, {k: show(q) for k, q in r[u].items()})
            print("    bits from the number of tokens", r["tokens_bits"], "| untaught", {k: show(q) for k, q in r["untaught"].items()})
            if "against_base" in r:
                print("    against the base", {k: v if isinstance(v, str) else show(v) + " " + v.get("verdict", "") for k, v in r["against_base"].items()}, "| NLL taught / base", r["gate_taught"])
        v = [out[f"{corpus} | {n}"]["verdict"] for n in pairs if n.startswith("mistral bul") and not shut[n]]
        if len(v) == 2:
            out[f"{corpus} | third language on Mistral"] = dict(verdict="узгоджується" if v == ["повторено"] * 2 else "не повторено" if "не повторено" in v else "невизначено")
            print(corpus, "third language on Mistral:", out[f"{corpus} | third language on Mistral"])
    return out


def selftest():
    out = run("cache", THIRD)
    old = json.loads((B.OUT / "cache_siblings.json").read_text())
    beside = json.loads((B.OUT / "d2_beside.json").read_text())
    for c in ("ntrex", "wmt24pp"):
        r = out[f"{c} | mistral pol/deu"]
        for k in ("pol", "deu", "mean"):
            assert all(abs(r["per_token"][k][i] - old[f"7b {c}"][k][i]) < 1e-9 for i in ("point", "lo", "hi")), (c, k)
        q = beside[f"{c} | siblings 7b"]
        assert abs(r["against_base"]["own_language_cheaper"]["point"] - q["taught_language_became_cheaper"]["point"]) < 1e-9 and r["verdict"] == old[f"7b {c}"]["verdict"]
    S = {m: cache_sums(m, "wmt24pp") for m in ("mistral-7b", "bielik-7b", "leolm-7b")}
    spec = THIRD["mistral pol/deu"]
    assert gates(S, spec, "wmt24pp", "cache") is None
    broken = dict(S, **{"bielik-7b": S["leolm-7b"]})                       # not taught Polish: must stay shut
    assert "NLL" in gates(broken, spec, "wmt24pp", "cache") and gates(dict(S, **{"leolm-7b": None}), spec, "wmt24pp", "cache") == "no data"
    print("selftest: the published third pair is reproduced; a model that was not taught its language stays shut")
    from statistics import NormalDist
    f = NormalDist().cdf
    for u in ("per_token", "same_text"):
        s = [(q["hi"] - q["lo"]) / 3.92 for q in (out["ntrex | mistral pol/deu"][u][k] for k in ("pol", "deu"))]
        print("sd of a language", u, [round(v, 3) for v in s], "P(both lower bounds > 0) for a true effect in each language:", {e: round(f(e / s[0] - 1.96) * f(e / s[1] - 1.96), 2) for e in (0.1, 0.15, 0.2, 0.3)})


if __name__ == "__main__":
    if sys.argv[1] == "selftest":
        selftest()
    else:
        CARD = "t4" if sys.argv[1:] == ["cache", "t4"] else "l4"
        R = run(sys.argv[1], PAIRS, *(sys.argv[2:] if CARD == "l4" else ()))
        if R:
            (B.OUT / f"da13_{sys.argv[1]}{'_t4' if CARD == 't4' else ''}.json").write_text(json.dumps(R, indent=1, ensure_ascii=False) + "\n")
