#!/usr/bin/env python3
"""Rules D1-D6 of results/2026-12-22_support/PLAN.md: delta against the declared languages of a model and against language adaptation.

    python scripts/bits_support.py            reads results/2026-12-22_{bits,support}/data, writes results/2026-12-22_support/{delta.csv, verdicts.json}
    python scripts/bits_support.py d2         D2 on NTREX with the two Llama-2 pairs (PLAN.md section 17) -> d2_eleven.json
    python scripts/bits_support.py selftest   synthetic deltas with a known answer, false positives of D1
"""
import csv
import json
import sys

import numpy as np

import bits_analyze as A

OUT = A.RES.parent / "2026-12-22_support"
LANGS = ("deu", "ces", "pol", "bul", "ukr", "tur", "ell")
CARD = dict(zip(LANGS, ("DE", "CS", "PL", "BG", "UK", "TR", "EL")))
GRID = (8, 11, 16, 23, 32, 64)
B, SEED, NPERM = 10000, 0, 100000
# measured name -> row of LANG_SUPPORT.csv
CARD_NAME = {"granite-3.3-2b": "Granite-3.3-2B", "granite-3.3-8b": "Granite-3.3-8B", "smollm3-3b": "SmolLM3-3B", "llama-3.2-1b": "Llama-3.2-1B", "llama-3.2-3b": "Llama-3.2-3B", "llama-3.1-8b": "Llama-3.1-8B",
             "phi-4-mini": "Phi-4-mini", "salamandra-2b": "Salamandra-2B", "falcon3-3b": "Falcon3-3B", "olmo-2-1b": "OLMo-2-1B", "eurollm-1.7b": "EuroLLM-1.7B", "gemma-3-4b-pt": "Gemma-3-4B", "qwen3-1.7b": "Qwen3-1.7B",
             "qwen2.5-0.5b": "Qwen2.5-0.5B", "qwen2.5-1.5b": "Qwen2.5-1.5B", "teuken-7b": "Teuken-7B", "aya-expanse-8b": "Aya-Expanse-8B"}
SEEN = {(m, x) for m in ("smollm3-3b", "llama-3.2-3b", "gemma-3-4b-pt", "eurollm-1.7b", "qwen3-1.7b") for x in ("ukr", "deu")} | {("qwen2.5-0.5b", "ukr")}


def delta16(m, corpus, lang, C, per_text=False, by="kl"):
    """[draws] delta at KL_EN(L=16), rotation 0, the common grid; clipped to the measured range [-1, 2]. Second value: the point is outside the grid.
    by="top1": the share of tokens whose most likely next token changed, in place of KL per token."""
    n, kl = A.SUMS.index("n"), A.SUMS.index(by)
    S = lambda g, L: m.S.get((corpus, "a", g, "", f"u{L}"))
    lv = [L for L in GRID if S(lang, L) is not None]
    en = (C @ S("eng", 16)[kl]) / (C @ S("eng", 16)[n])
    if per_text:
        en = en * (C @ S("eng", 16)[n]) / (C @ S(lang, 16)[n])
    y = np.log(np.stack([(C @ S(lang, L)[kl]) / (C @ S(lang, L)[n]) for L in lv], -1))
    b, ex = A.b_at(en, np.log2(lv), y)
    return np.clip(b - 4, -1, 2), bool(ex[0])


def fam_mean(vals, fam):
    """vals [models, ...] -> mean over models of a family, then over families."""
    fam = np.asarray(fam)
    return np.mean([vals[fam == f].mean(0) for f in sorted(set(fam))], 0)


def boot(vals, fam, seed=SEED + 1):
    """vals [models, 1 + B]: column 0 is the full sample. Families are resampled, windows are already resampled in the columns."""
    fam = np.asarray(fam)
    F = np.stack([vals[fam == f].mean(0) for f in sorted(set(fam))])
    pick = np.random.default_rng(seed).integers(0, len(F), (vals.shape[1] - 1, len(F)))
    out = np.concatenate([[F[:, 0].mean()], np.take_along_axis(F[:, 1:].T, pick, 1).mean(1)])
    return dict(A.ci(out), families=len(F), models=len(vals))


def d1(D, lab, fam, langs=LANGS, seed=SEED):
    """D {model: {lang: [1 + B]}}, lab {model: {lang: 0/1}}. None when no model qualifies."""
    ms = [m for m in D if m in lab and all(x in D[m] for x in langs) and 0 < sum(lab[m][x] for x in langs) < len(langs)]
    if not ms:
        return None
    X = np.stack([np.stack([D[m][x] for x in langs]) for m in ms])                      # models, langs, draws
    Y = np.array([[lab[m][x] for x in langs] for m in ms], bool)
    diff = lambda x, y: (x * ~y).sum(-1) / (~y).sum(-1) - (x * y).sum(-1) / y.sum(-1)
    v = np.stack([diff(X[i].T, Y[i]) for i in range(len(ms))])
    f = [fam[m] for m in ms]
    r = dict(boot(v, f), by_model={m: float(v[i, 0]) for i, m in enumerate(ms)})
    rng = np.random.default_rng(seed + 2)
    perm = np.stack([diff(X[i, :, 0][None], rng.permuted(np.tile(Y[i], (NPERM, 1)), axis=1)) for i in range(len(ms))])
    r["p_perm"] = float((1 + (fam_mean(perm, f) >= r["point"] - 1e-12).sum()) / (1 + NPERM))
    ok = r["models"] >= 6 and r["families"] >= 4
    v = "спростовано" if r["hi"] < 0.05 else "підтверджено" if r["lo"] > 0 and r["p_perm"] < 0.01 else "невизначено"
    r["verdict"] = v if ok else f"проміжний ({r['models']} моделей, {r['families']} родин): {v}"
    return r






def cluster_boot(units, fit, nb=2000, seed=SEED + 4):
    """units: {cluster: [items]}; fit(list of items, window draw) -> coefficients. Clusters are resampled; draw 0 is the full sample."""
    keys = sorted(units)
    rng = np.random.default_rng(seed)
    out = [fit([x for k in keys for x in units[k]], 0)]
    for b in range(nb):
        out.append(fit([x for i in rng.integers(0, len(keys), len(keys)) for x in units[keys[i]]], 1 + b))
    return np.array(out, float)


def regress(sel, w, D, cols, language=False):
    """delta ~ model constants + columns (+ language constants). sel: models (repeats allowed). NaN where a coefficient is not identified."""
    y = np.concatenate([[D[m][x][w] for x in LANGS] for m in sel])
    k = len(sel)
    X = [np.repeat(np.eye(k), 7, 0)]
    if language:
        X.append(np.tile(np.eye(7)[:, 1:], (k, 1)))
    X.append(np.concatenate([np.array([[c[m][x] for c in cols] for x in LANGS], float) for m in sel]))
    X = np.concatenate(X, 1)
    c, _, rank, _ = np.linalg.lstsq(X, y, rcond=None)
    return c[-len(cols):] if rank == X.shape[1] else np.full(len(cols), np.nan)


def coef(D, ms, fam, cols, names, language=False):
    units = {}
    for m in ms:
        units.setdefault(fam[m], []).append(m)
    r = cluster_boot(units, lambda sel, w: regress(sel, w, D, cols, language))
    return dict({n: A.ci(r[:, i]) for i, n in enumerate(names)}, models=len(ms), families=len(units), undefined_draws=float(np.isnan(r[1:, 0]).mean()))


def holds(c, sign=-1):
    return bool(c["hi"] < 0 if sign < 0 else c["lo"] > 0)


def d2(D, pairs, fam):
    """pairs: [(base, adapted, lang, others taught)]. Difference in differences; bootstrap over pairs (rule) and over base families (beside)."""
    P = [p for p in pairs if p[0] in D and p[1] in D and all(x in D[m] for m in p[:2] for x in LANGS)]
    if not P:
        return None
    drop, did, near, sl, by = [], [], [], [], {}
    for b, a, x, taught in P:
        d = {g: D[b][g] - D[a][g] for g in LANGS}
        others = [g for g in LANGS if g != x and g not in taught]
        close = min(others, key=lambda g: abs(D[b][g][0] - D[b][x][0]))
        drop.append(d[x])
        did.append(d[x] - np.mean([d[g] for g in others], 0))
        near.append(d[x] - d[close])
        by[f"{b} -> {a}"] = dict(lang=x, base=float(D[b][x][0]), adapted=float(D[a][x][0]), drop=A.ci(d[x]), others_drop=float(np.mean([d[g][0] for g in others])), did=A.ci(did[-1]), closest=close, against_closest=A.ci(near[-1]),
                                 floor=bool(D[b][x][0] < 0.10), relative_drop=float(d[x][0] / D[b][x][0]))
        if taught:                       # description only: every language the adapted model was taught against the mean of the untaught ones
            un = np.mean([d[g] for g in others], 0)
            by[f"{b} -> {a}"]["taught"] = {g: dict(base=float(D[b][g][0]), adapted=float(D[a][g][0]), drop=A.ci(d[g]), drop_minus_untaught=A.ci(d[g] - un)) for g in (x, *taught)}
            by[f"{b} -> {a}"]["untaught"] = {g: dict(base=float(D[b][g][0]), adapted=float(D[a][g][0]), drop=A.ci(d[g])) for g in others}
        if x in ("ukr", "bul", "pol", "ces"):
            by[f"{b} -> {a}"]["did_non_slavic"] = A.ci(d[x] - np.mean([d[g] for g in ("deu", "tur", "ell") if g not in taught], 0))

    def summ(v, keep=slice(None), by_family=False):
        v = np.stack(v)[keep]
        ids = [p[0] for p in P] if by_family else list(range(len(P)))
        ids = [fam[i] for i in ids] if by_family else ids
        return boot(v, np.array(ids)[keep], seed=SEED + 5) if len(v) else None
    nofl = np.array([D[b][x][0] >= 0.10 for b, _, x, _ in P])
    r = dict(did=summ(did), drop=summ(drop), against_closest=summ(near), did_by_base_family=summ(did, by_family=True), did_without_floor=summ(did, nofl), share_positive=float(np.mean([v[0] > 0 for v in did])), pairs=len(P),
             languages=len({p[2] for p in P}), by_pair=by)
    v = "підтверджено" if r["did"]["lo"] > 0 and r["share_positive"] >= 0.75 and r["drop"]["lo"] > 0 else "спростовано" if r["did"]["hi"] < 0 else "невизначено"
    if v == "підтверджено" and r["against_closest"]["lo"] <= 0:
        v += " (загальне зменшення, не доведено, що саме для цієї мови)"
    r["verdict"] = v if r["pairs"] >= 5 and r["languages"] >= 3 else f"проміжний ({r['pairs']} пар, {r['languages']} мов): {v}"
    return r


def siblings(D, pairs):
    """Two adaptations of one base, taught different languages x and y: the base cancels and the languages swap roles. Description beside D2."""
    out = {}
    for i, (b, a, x, tx) in enumerate(pairs):
        for b2, a2, y, ty in pairs[i + 1:]:
            if b2 == b and x != y and y not in tx and x not in ty and all(g in D.get(m, {}) for m in (a, a2) for g in (x, y)):
                u, v = D[a2][x] - D[a][x], D[a][y] - D[a2][y]
                out[f"{a} ({x}) / {a2} ({y})"] = {x: A.ci(u), y: A.ci(v), "mean": A.ci((u + v) / 2)}
    return out


def drop_contrast(Dn, Dw, pairs):
    """D-A4: [drop of delta_X on NTREX - drop on WMT24++] of each pair with both corpora; "differs" when the lower bound is above 0. The windows of the two corpora are drawn independently."""
    out = {}
    for b, a, x, _ in pairs:
        if all(x in D.get(m, {}) for D in (Dn, Dw) for m in (b, a)):
            q = A.ci((Dn[b][x] - Dn[a][x]) - (Dw[b][x] - Dw[a][x]))
            out[f"{b} -> {a}"] = dict(lang=x, **q, differs=bool(q["lo"] > 0))
    return out


def d3(DF, DN, keep):
    """Pearson r and median |difference| of FLORES and NTREX deltas; bootstrap over models with both window draws. keep(model, lang)."""
    P = {m: [x for x in LANGS if x in DF.get(m, {}) and x in DN.get(m, {}) and keep(m, x)] for m in DF}
    P = {m: v for m, v in P.items() if v}
    n = sum(map(len, P.values()))
    if n < 4:
        return None

    def fit(items, w, seen_center):
        f, g, k = [], [], []
        for j, m in enumerate(items):
            for x in P[m]:
                f.append(DF[m][x][w]); g.append(DN[m][x][w]); k.append(j)
        f, g, k = np.array(f), np.array(g), np.array(k)
        med = np.median(np.abs(f - g))
        if seen_center:
            for j in set(k):
                f[k == j] -= f[k == j].mean(); g[k == j] -= g[k == j].mean()
        with np.errstate(all="ignore"):
            return [np.corrcoef(f, g)[0, 1] if len(set(items)) > 1 or seen_center else np.nan, med]
    u = {m: [m] for m in P}
    r, c = cluster_boot(u, lambda s, w: fit(s, w, False)), cluster_boot(u, lambda s, w: fit(s, w, True))
    out = dict(r=A.ci(r[:, 0]), median_abs_diff=A.ci(r[:, 1]), r_within_model=A.ci(c[:, 0]), pairs=n, models=len(P))
    a, b = out["r"], out["median_abs_diff"]
    out["verdict"] = "підтверджено" if a["lo"] > 0.8 and b["point"] < 0.1 else "спростовано" if a["hi"] < 0.8 or b["lo"] > 0.1 else "невизначено"
    return out


SEEN_FAMILY_OF = ("smollm3-3b", "llama-3.2-3b", "gemma-3-4b-pt", "qwen3-1.7b", "olmo-2-1b", "eurollm-1.7b")    # deltas read before rule D6


def d6(D, nll, tok, fam, adapted, seen=SEEN_FAMILY_OF):
    """Rule D6 (amendment D-A3): delta ~ model + ln NLL per character + ln tokens per character, only families whose deltas nobody had read when the rule was written."""
    old = {fam[m] for m in seen if m in fam}
    ms = [m for m in D if fam[m] not in old and m not in adapted and not m.startswith("qwen2.5") and all(x in D[m] for x in LANGS)]
    fams = sorted({fam[m] for m in ms})
    if len(fams) < 2:
        return None
    f = lambda sel, language=False: coef(D, sel, fam, [nll, tok], ["nll", "tokens"], language)
    r = dict(f(ms), by_model={m: regress([m], 0, D, [nll])[0] for m in ms}, without_family={g: float(regress([m for m in ms if fam[m] != g], 0, D, [nll, tok])[0]) for g in fams})
    c = r["nll"]
    v = "підтверджено" if c["lo"] > 0 and min(r["without_family"].values()) > 0 else "спростовано" if c["hi"] * np.log(2) < 0.05 else "невизначено"
    if len(fams) >= 3:
        r["with_language"] = f(ms, True)
        if v == "підтверджено" and not r["with_language"]["nll"]["lo"] > 0:
            v += " (не відокремлено від самої мови)"
    r["verdict"] = v if len(fams) >= 4 else f"проміжний ({len(fams)} родин): {v}"
    return r


LATIN, OTHER = ("deu", "ces", "pol", "tur"), ("bul", "ukr", "ell")


def d6_extra(D, nll, tok, ms, fam):
    """Description after the data (core_6): is D6 carried by the token coefficient, and does it hold inside one script? The rule itself is d6()."""
    def slope(sel, w, langs, cols):
        y = np.concatenate([(lambda v: v - v.mean())(np.array([D[m][x][w] for x in langs])) for m in sel])          # model constants removed
        X = np.concatenate([(lambda v: v - v.mean(0))(np.array([[c[m][x] for c in cols] for x in langs], float)) for m in sel])
        c, _, rank, _ = np.linalg.lstsq(X, y, rcond=None)
        return c if rank == X.shape[1] else np.full(len(cols), np.nan)
    units = {}
    for m in ms:
        units.setdefault(fam[m], []).append(m)
    out = {}
    for g, langs in (("all", LANGS), ("latin", LATIN), ("non_latin", OTHER)):
        a, b = (cluster_boot(units, lambda sel, w: slope(sel, w, langs, cols)) for cols in ([nll], [nll, tok]))
        x, z = (np.concatenate([(lambda v: v - v.mean())(np.array([c[m][l] for l in langs])) for m in ms]) for c in (nll, tok))
        r = float(np.corrcoef(x, z)[0, 1])
        out[g] = dict(nll_only=A.ci(a[:, 0]), nll_with_tokens=A.ci(b[:, 0]), tokens=A.ci(b[:, 1]), r_within_model=r, vif=1 / (1 - r * r), nll_only_by_model={m: float(slope([m], 0, langs, [nll])[0]) for m in ms},
                      vif_by_model={m: float(1 / (1 - np.corrcoef([nll[m][l] for l in langs], [tok[m][l] for l in langs])[0, 1] ** 2)) for m in ms})
    return out


def own_kl(ms, pairs, C, corpus):
    """KL per token at L=16, adapted over base, each language by itself (no division by English); description after the data (core_6)."""
    kl, n = A.SUMS.index("kl"), A.SUMS.index("n")
    f = lambda m, x: (C @ ms[m].S[corpus, "a", x, "", "u16"][kl]) / (C @ ms[m].S[corpus, "a", x, "", "u16"][n])
    out = {}
    for b, a, x, _ in pairs:
        if b in ms and a in ms:
            out[f"{b} -> {a}"] = dict(lang=x, ratio={g: A.ci(f(a, g) / f(b, g)) for g in ("eng", *LANGS) if all((corpus, "a", g, "", "u16") in ms[m].S for m in (a, b))})
    return out


def selftest_d6(rng):
    """Six new families. NLL = language part + model part. Delta follows the NLL, only the language, or nothing."""
    ms = [f"m{i}" for i in range(6)]
    fam = {m: m for m in ms}
    hard = dict(zip(LANGS, (0.0, 0.1, 0.1, 0.3, 0.35, 0.3, 0.25)))
    for tag in ("nothing", "language only", "nll 0.6"):
        got = []
        for _ in range(25):
            nll = {m: {x: hard[x] + rng.normal(0, 0.2) for x in LANGS} for m in ms}
            tok = {m: {x: rng.normal(0, 0.2) for x in LANGS} for m in ms}
            mean = lambda m, x: {"nothing": 0.15, "language only": 0.15 + hard[x], "nll 0.6": 0.15 + 0.6 * nll[m][x]}[tag]
            D = {m: {x: mean(m, x) + rng.normal(0, 0.07) + rng.normal(0, 0.03, 2001) for x in LANGS} for m in ms}
            r = d6(D, nll, tok, fam, set())
            got.append((r["verdict"].startswith("підтверджено"), r["verdict"] == "підтверджено", r["nll"]["point"]))
        g = np.array(got, float).mean(0)
        print(f"D6 {tag}: lower bound > 0 in {g[0]:.2f}, also with language constants {g[1]:.2f}, mean coefficient {g[2]:+.2f}")
    assert abs(g[2] - 0.6) < 0.06 and g[1] > 0.8


def selftest_contrast(rng):
    e = lambda c: c + rng.normal(0, .02, 2000)
    Dn = {"b": {"pol": e(.4), "ukr": e(.4)}, "a": {"pol": e(.1), "ukr": e(.1)}}
    Dw = {"b": {"pol": e(.4), "ukr": e(.4)}, "a": {"pol": e(.4), "ukr": e(.1)}}
    r = drop_contrast(Dn, Dw, [("b", "a", "pol", [])]), drop_contrast(Dn, Dw, [("b", "a", "ukr", [])]), drop_contrast(Dn, {}, [("b", "a", "ukr", [])])
    assert r[0]["b -> a"]["differs"] and abs(r[0]["b -> a"]["point"] - .3) < .15 and r[2] == {}, r
    assert abs(r[1]["b -> a"]["point"]) < .15, r


def selftest():
    selftest_contrast(np.random.default_rng(1))
    rng = np.random.default_rng(3)
    card = labels()
    ms = [m for m, n in CARD_NAME.items() if n in card and m not in ("teuken-7b", "aya-expanse-8b", "granite-3.3-8b", "llama-3.1-8b") and "?" not in card[n].values()]
    lab = {m: {x: int(v) for x, v in card[CARD_NAME[m]].items()} for m in ms}
    fam = {m: m.split("-")[0] for m in ms}
    hard = dict(zip(LANGS, (0.0, 0.05, 0.05, 0.12, 0.12, 0.10, 0.15)))
    for tag, eff in (("language only", 0.0), ("declared -0.20", 0.20)):
        res = []
        for _ in range(12):
            D = {m: {x: hard[x] + eff * (1 - lab[m][x]) + rng.normal(0, 0.05) + rng.normal(0, 0.03, 2001) for x in LANGS} for m in ms}
            r, c = d1(D, lab, fam), coef(D, ms, fam, [lab], ["declared"], True)
            res.append(("підтверджено" in r["verdict"], holds(c["declared"]), c["declared"]["point"]))
        res = np.array(res, float)
        print(f"{tag}: D1 rule confirmed {res[:, 0].mean():.2f}, language-adjusted coefficient below 0 in {res[:, 1].mean():.2f}, mean coefficient {res[:, 2].mean():+.3f}")
    assert abs(res[:, 2].mean() + 0.2) < 0.04 and res[:, 1].mean() > 0.8
    # D2: the adapted language alone falls by 0.2; then every delta shrinks by half; then forgetting only
    z = lambda a: a + rng.normal(0, 0.02, 2001)
    for tag, f, want in (("specific", lambda x, X, v: v - 0.2 * (x == X), "підтверджено"), ("forgetting", lambda x, X, v: v + 0.2 * (x != X), "невизначено")):
        D, P = {}, []
        for i, X in enumerate(("ukr", "bul", "pol", "deu", "ukr", "bul")):
            base = {x: 0.1 + 0.2 * rng.random() for x in LANGS}
            D[f"b{i}"], D[f"a{i}"] = {x: z(base[x]) for x in LANGS}, {x: z(f(x, X, base[x])) for x in LANGS}
            P.append((f"b{i}", f"a{i}", X, ()))
        r = d2(D, P, {k: k for k in D})
        print("D2", tag, r["verdict"], round(r["did"]["point"], 3))
        assert r["verdict"].startswith(want), r
    selftest_d6(rng)
    print("ok")


def labels():
    return {r["model"]: {x: r[CARD[x]] for x in LANGS} for r in csv.DictReader(open(OUT / "LANG_SUPPORT.csv"))}


def main():
    rng = np.random.default_rng(SEED)
    CC = dict(flores=A.draws(rng), ntrex=A.draws(rng), wmt24pp=A.draws(rng))
    chars = {**json.loads((OUT / "ids_meta.json").read_text())["chars"], **json.loads((OUT / "wmt24pp/ids_meta.json").read_text())["chars"]}
    ms = {}
    for d in sorted([*(A.RES / "data").glob("*/windows.csv"), *(OUT / "data").glob("*/windows.csv")]):
        if ".rot" in d.parent.name or (d.parent.name.startswith("olmo") and "legacy" in d.parent.name):
            continue
        m = A.Model(d.parent)
        ms[m.name] = m
    if (OUT / "p2_extra.csv").exists():   # sum p^2 of runs made before it was saved (a property of the unquantized model)
        for r in A.csv.DictReader(open(OUT / "p2_extra.csv")):
            ms[r["model"]].p2.setdefault((r["corpus"], r["lang"]), float(r["p2_mean"]))
    SI = {k: A.SUMS.index(k) for k in A.SUMS}
    V, tab, D = dict(models=sorted(ms)), [], {(c, v): {} for c in CC for v in ("a", "b", "noise", "sens", "top1")}
    TOK, NLL, parts = {c: {} for c in CC}, {c: {} for c in CC}, []
    tok, nll = TOK["ntrex"], NLL["ntrex"]
    for name, m in ms.items():
        for c, C in CC.items():
            if (c, "a", "eng", "", "u16") not in m.S:
                continue
            for x in LANGS:
                if (c, "a", x, "", "u16") not in m.S:
                    continue
                en, xx = m.S[c, "a", "eng", "", "u16"], m.S[c, "a", x, "", "u16"]
                d, ex = delta16(m, c, x, C)
                D[c, "a"].setdefault(name, {})[x] = d
                D[c, "b"].setdefault(name, {})[x] = delta16b(m, c, x, C)
                noise = 0.5 * np.log2((1 - m.p2[c, x]) / (1 - m.p2[c, "eng"])) if (c, x) in m.p2 and (c, "eng") in m.p2 else np.nan
                D[c, "noise"].setdefault(name, {})[x] = d - noise
                D[c, "sens"].setdefault(name, {})[x] = np.full_like(d, noise)
                t1, tx = delta16(m, c, x, C, by="top1")
                D[c, "top1"].setdefault(name, {})[x] = t1
                qr, qt = A.ci(d - noise), A.ci(t1)
                parts.append([c, name, m.family, x, f"{d[0]:.4f}", f"{noise:.4f}", *(f"{qr[i]:.4f}" for i in ("point", "lo", "hi")), *(f"{qt[i]:.4f}" for i in ("point", "lo", "hi")), int(tx),
                              *(f"{s[SI['top1']].sum() / s[SI['n']].sum():.5f}" for s in (en, xx))])
                tc = np.log(xx[SI["n"]].sum() / sum(chars[c][x])) - np.log(en[SI["n"]].sum() / sum(chars[c]["eng"]))
                nc = np.log(xx[SI["nfp"]].sum() / sum(chars[c][x])) - np.log(en[SI["nfp"]].sum() / sum(chars[c]["eng"]))
                TOK[c].setdefault(name, {})[x], NLL[c].setdefault(name, {})[x] = tc, nc
                k = lambda s: s[SI["kl"]].sum() / s[SI["n"]].sum()
                q = A.ci(d)
                tab.append([c, name, m.family, x, *(f"{q[i]:.4f}" for i in ("point", "lo", "hi")), int(ex), f"{D[c, 'b'][name][x][0]:.4f}", f"{noise:.4f}", f"{delta16(m, c, x, C[:1], True)[0][0]:.4f}", f"{k(en):.6g}", f"{k(xx):.6g}", f"{tc:.4f}", f"{nc:.4f}", int((name, x) in SEEN)])
    A.write_csv(OUT / "delta.csv", ["corpus", "model", "family", "lang", "delta", "lo", "hi", "outside_grid", "delta_aligned_positions", "delta_equal_logit_noise", "delta_same_text", "kl16_eng", "kl16_lang", "ln_tokens_per_char_vs_eng", "ln_nll_per_char_vs_eng", "seen_before_rules"], tab)
    A.write_csv(OUT / "parts.csv", ["corpus", "model", "family", "lang", "delta", "sensitivity_part", "rest", "rest_lo", "rest_hi", "delta_top1", "delta_top1_lo", "delta_top1_hi", "top1_outside_grid", "top1_changed_eng_L16", "top1_changed_lang_L16"], parts)
    card = labels()
    lab = {m: {x: int(v) for x, v in card[CARD_NAME[m]].items()} for m in ms if CARD_NAME.get(m) in card and "?" not in card[CARD_NAME[m]].values()}
    fam = {m: ms[m].family for m in ms}
    full = lambda DD: [m for m in DD if m in lab and all(x in DD[m] for x in LANGS)]
    Da = D["ntrex", "a"]
    V["D1"] = {v: d1(D["ntrex", v], lab, fam) for v in ("a", "b", "noise", "top1")}
    V["D1_language_adjusted"] = {v: coef(D["ntrex", v], full(D["ntrex", v]), fam, [lab], ["declared"], True) for v in ("a", "b", "noise", "top1") if len(full(D["ntrex", v])) >= 3}
    V["D1_without_seen_models"] = d1({m: v for m, v in Da.items() if m not in ("smollm3-3b", "llama-3.2-3b")}, lab, fam)
    V["D1_new_languages_only"] = d1(Da, lab, fam, langs=("ces", "pol", "bul", "tur", "ell"))
    pairs = [(r["base"], r["adapted"], {v: k for k, v in CARD.items()}[r["lang"]], tuple({v: k for k, v in CARD.items()}[t] for t in r["other_languages_also_taught"].split())) for r in csv.DictReader(open(OUT / "pairs.csv"))]
    V["D2"] = {v: d2(D["ntrex", v], pairs, fam) for v in ("a", "b", "noise", "sens", "top1")}
    V["D2_without_pllum"] = d2(Da, [p for p in pairs if p[1] != "pllum-8b"], fam)          # its adapted model was read before the base (D-A4)
    V["D2_siblings"] = {f"{c} {v}": siblings(D[c, v], pairs) for c in ("ntrex", "wmt24pp") for v in ("a", "b", "top1")}
    V["D2_drop_ntrex_minus_wmt24pp"] = {v: drop_contrast(D["ntrex", v], D["wmt24pp", v], pairs) for v in ("a", "top1")}
    V["D2_wmt24pp"] = {v: d2(D["wmt24pp", v], pairs, fam) for v in ("a", "noise", "top1")}
    adapted = {p[1] for p in pairs}
    ok = lambda m: m not in adapted and not m.startswith("qwen2.5")
    V["D3"] = dict(new=d3(D["flores", "a"], Da, lambda m, x: ok(m) and (m, x) not in SEEN), seen=d3(D["flores", "a"], Da, lambda m, x: ok(m) and (m, x) in SEEN), all=d3(D["flores", "a"], Da, lambda m, x: ok(m)),
                   all_with_qwen25=d3(D["flores", "a"], Da, lambda m, x: m not in adapted))
    f = full(Da)
    if len(f) >= 3:
        within = lambda t: np.concatenate([np.array([t[m][x] for x in LANGS]) - np.mean([t[m][x] for x in LANGS]) for m in f])
        r = float(np.corrcoef(within(lab), within(tok))[0, 1])
        V["D4"] = dict(R1=coef(Da, f, fam, [lab, tok], ["declared", "tokens"]), R2=coef(Da, f, fam, [nll, tok], ["nll", "tokens"]), R3=coef(Da, f, fam, [lab, nll, tok], ["declared", "nll", "tokens"]),
                       R1_aligned=coef(D["ntrex", "b"], f, fam, [lab, tok], ["declared", "tokens"]), r_declared_tokens=r, VIF=1 / (1 - r * r), r_declared_nll=float(np.corrcoef(within(lab), within(nll))[0, 1]))
        c = V["D4"]["R1"]["declared"]
        V["D4"]["verdict"] = "не розділити" if V["D4"]["VIF"] > 5 else "підтверджено" if c["hi"] < 0 else "спростовано" if c["lo"] > 0 else "невизначено"
    six = lambda c, v: d6(D[c, v], NLL[c], TOK[c], fam, adapted)
    sel6 = lambda c: [m for m in D[c, "a"] if fam[m] not in {fam[o] for o in SEEN_FAMILY_OF if o in fam} and m not in {p[1] for p in pairs} and not m.startswith("qwen2.5") and all(x in D[c, "a"][m] for x in LANGS)]
    V["D6_extra"] = d6_extra(D["ntrex", "a"], nll, tok, sel6("ntrex"), fam)
    V["D2_own_kl"] = {c: own_kl(ms, pairs, CC[c], c) for c in ("ntrex", "wmt24pp")}
    V["D6"] = dict(ntrex=six("ntrex", "a"), noise_removed=six("ntrex", "noise"), sensitivity_part=six("ntrex", "sens"), top1=six("ntrex", "top1"), flores=six("flores", "a"), wmt24pp=six("wmt24pp", "a"), wmt24pp_top1=six("wmt24pp", "top1"))
    pts = {m: [v[0] for v in d.values()] for m, d in Da.items()}
    V["D5"] = dict(share_positive=float(np.mean([x > 0 for m, p in pts.items() if m not in adapted for x in p])), pairs=sum(len(p) for m, p in pts.items() if m not in adapted), by_model={m: f"{sum(x > 0 for x in p)}/{len(p)}" for m, p in pts.items()})
    (OUT / "verdicts.json").write_text(json.dumps(V, indent=1, ensure_ascii=False) + "\n")
    r = V["D1"]["a"]
    adj = V["D1_language_adjusted"].get("a")
    print("D1 —", r and (r["verdict"], {k: round(r[k], 3) for k in ("point", "lo", "hi", "p_perm")}, {k: round(x, 2) for k, x in r["by_model"].items()}), "| (b):", V["D1"]["b"] and V["D1"]["b"]["verdict"], "| noise removed:", V["D1"]["noise"] and V["D1"]["noise"]["verdict"])
    print("   language-adjusted declared:", adj and {k: round(x, 3) for k, x in adj["declared"].items()}, "->", "картка відокремлена від мови" if adj and holds(adj["declared"]) else "не відокремлено від самої мови", adj and (adj["models"], adj["families"]))
    r = V["D1"]["top1"]
    print("D1 top-1 —", r and (r["verdict"], {k: round(r[k], 3) for k in ("point", "lo", "hi", "p_perm")}))
    for k, r in [*((f"ntrex {v}", V["D2"][v]) for v in ("b", "noise", "sens", "top1")), *((f"wmt24pp {v}", V["D2_wmt24pp"][v]) for v in V["D2_wmt24pp"])]:
        print("D2", k, "—", r and (r["verdict"], "did", {i: round(r["did"][i], 3) for i in ("point", "lo", "hi")}, "drop", {i: round(r["drop"][i], 3) for i in ("point", "lo", "hi")}))
    for c, o in V["D2_siblings"].items():
        for k, r in o.items():
            print("siblings", c, k, {i: [round(q[j], 2) for j in ("point", "lo", "hi")] for i, q in r.items()})
    for k, r in V["D2_drop_ntrex_minus_wmt24pp"]["a"].items():
        print("D2 drop, NTREX - WMT24++ —", k, r["lang"], [round(r[i], 3) for i in ("point", "lo", "hi")], "розходження" if r["differs"] else "")
    r = V["D2"]["a"]
    print("D2 —", r and (r["verdict"], {k: round(r["did"][k], 3) for k in ("point", "lo", "hi")}, {k: (round(x["base"], 2), round(x["adapted"], 2), round(x["did"]["point"], 2)) for k, x in r["by_pair"].items()}))
    for k, r in V["D3"].items():
        print("D3", k, "—", r and (r["verdict"], r["pairs"], r["models"], "r", {i: round(x, 3) for i, x in r["r"].items()}, "median", {i: round(x, 3) for i, x in r["median_abs_diff"].items()}, "within", round(r["r_within_model"]["point"], 2)))
    if "D4" in V:
        print("D4 —", V["D4"]["verdict"], {k: {n: [round(x[i], 3) for i in ("point", "lo", "hi")] for n, x in V["D4"][k].items() if isinstance(x, dict)} for k in ("R1", "R2", "R3")}, "VIF", round(V["D4"]["VIF"], 2), "r(card, NLL)", round(V["D4"]["r_declared_nll"], 2))
    print("D5 —", V["D5"])
    i3 = lambda q: "{point:+.2f} [{lo:+.2f}, {hi:+.2f}]".format(**q)
    for k, r in V["D6_extra"].items():
        print("D6 extra", k, "NLL alone", i3(r["nll_only"]), "| with tokens", i3(r["nll_with_tokens"]), "tokens", i3(r["tokens"]), f"| VIF {r['vif']:.2f} r {r['r_within_model']:+.2f}", {m: (round(x, 2), round(r["vif_by_model"][m], 1)) for m, x in r["nll_only_by_model"].items()})
    for c, o in V["D2_own_kl"].items():
        for k, r in o.items():
            print("own KL", c, k, r["lang"], {g: i3(q).replace("+", "") for g, q in r["ratio"].items()})
    for k, r in V["D6"].items():
        print("D6", k, "—", r and (r["verdict"], r["models"], {i: round(x, 3) for i, x in r["nll"].items()}, "without family", {i: round(x, 2) for i, x in r["without_family"].items()}))


def delta16b(m, c, x, C):
    n, kl = A.SUMS.index("n"), A.SUMS.index("kl")
    S = lambda g, L: m.S.get((c, "b", g, x, f"u{L}"))
    lv = [L for L in GRID if S(x, L) is not None]
    en = (C @ S("eng", 16)[kl]) / (C @ S("eng", 16)[n])
    b, _ = A.b_at(en, np.log2(lv), np.log(np.stack([(C @ S(x, L)[kl]) / (C @ S(x, L)[n]) for L in lv], -1)))
    return np.clip(b - 4, -1, 2)


def main_d2():
    """Amendment D-A13 (PLAN.md section 17): D2 on NTREX with the two Llama-2 pairs, eleven pairs. Only D2 is recomputed, so that models measured
    for later amendments (Occiglot, BgGPT-7B, Llama-2-7B) do not enter verdicts that are already closed. Same draws as main(); writes d2_eleven.json."""
    i3 = lambda q: "{point:+.3f} [{lo:+.3f}, {hi:+.3f}]".format(**q)
    rng = np.random.default_rng(SEED)
    _, C = A.draws(rng), A.draws(rng)                     # main() draws flores, then ntrex: keep the same ntrex draws
    ms = {}
    for d in sorted([*(A.RES / "data").glob("*/windows.csv"), *(OUT / "data").glob("*/windows.csv")]):
        if ".rot" in d.parent.name or (d.parent.name.startswith("olmo") and "legacy" in d.parent.name):
            continue
        m = A.Model(d.parent)
        ms[m.name] = m
    CARD_INV = {v: k for k, v in CARD.items()}
    pairs = [(r["base"], r["adapted"], CARD_INV[r["lang"]], tuple(CARD_INV[t] for t in r["other_languages_also_taught"].split())) for r in csv.DictReader(open(OUT / "pairs.csv"))]
    need = {m for p in pairs for m in p[:2]}
    Da = {}
    for name in need & ms.keys():
        m = ms[name]
        for x in LANGS:
            if ("ntrex", "a", x, "", "u16") in m.S:
                Da.setdefault(name, {})[x] = delta16(m, "ntrex", x, C)[0]
    fam = {m: ms[m].family for m in ms}
    old = d2({m: v for m, v in Da.items() if m not in ("qra-7b", "leolm-llama2-7b")}, pairs, fam)
    new = d2(Da, pairs, fam)
    keep = lambda r: {k: r[k] for k in r if k != "by_pair"} | {"by_pair": {p: {k: q[k] for k in ("lang", "drop", "did", "others_drop")} for p, q in r["by_pair"].items()}}
    (OUT / "d2_eleven.json").write_text(json.dumps(dict(nine_pairs_check=keep(old), eleven_pairs=keep(new)), indent=1, ensure_ascii=False) + "\n")
    for k, r in (("9", old), ("11", new)):
        print(k, "pairs:", r["verdict"], "did", i3(r["did"]), "drop", i3(r["drop"]), "share", round(r["share_positive"], 2), "pairs", r["pairs"])
    for p, q in new["by_pair"].items():
        if "llama-2" in p:
            print("   ", p, "did", i3(q["did"]), "drop", i3(q["drop"]))



if __name__ == "__main__":
    selftest() if sys.argv[1:] == ["selftest"] else main_d2() if sys.argv[1:] == ["d2"] else main()
