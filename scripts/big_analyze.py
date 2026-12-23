#!/usr/bin/env python3
"""Rules V1-V5 of results/2026-12-23_big/PLAN.md: the D6 regression, the level of the surcharge and the comparison with small models of the same family, on models of 10B and more.

    python scripts/big_analyze.py            reads results/2026-12-23_big/data and the committed small models; writes delta.csv, verdicts.json of the big study only
    python scripts/big_analyze.py reduce RAW   gate of every model, then RAW (bits/ of the runs) -> data/ of this study
    python scripts/big_analyze.py small      the same rule on the known small relatives (what was visible before the plan)
    python scripts/big_analyze.py selftest   how often each rule says yes on synthetic deltas
"""
import csv
import itertools
import json
import pathlib
import sys

import numpy as np

import bits_analyze as A
import bits_support as S

OUT = A.RES.parent / "2026-12-23_big"
L = S.LANGS
SIX = ("gemma-3-12b-pt", "nemo-12b", "olmo-2-13b", "qwen3-14b", "falcon3-10b", "phi-4-14b")          # frozen; family of each: its own
PAIRS = (("gemma-3-4b-pt", "gemma-3-12b-pt"), ("qwen3-1.7b", "qwen3-14b"), ("falcon3-3b", "falcon3-10b"), ("olmo-2-1b", "olmo-2-13b"))
ALLOWED = {*SIX, "gemma-3-27b-pt", "mistral-small-24b", "gemma-3-12b-it", "mamaylm-12b", "pllum-12b"}
TRIO = ("gemma-2-9b-it", "mamaylm-9b", "bggpt-9b")                                                     # ordered by the coordinator for the rules of core, 23 Dec 15:35; no rule of this study reads them
SMALL = tuple(p[0] for p in PAIRS)
PERM = np.array(list(itertools.permutations(range(7))))
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571}
HALF = 0.35                                                                                           # half of the coefficient of D6 (0.69)
FORECAST = 0.552                                                                                      # results/paper/PREDICT_RULE.md


def slope_rule(D, nll, tok, ms, full=False):
    """The rule D6, same thresholds as bits_support.d6, with an explicit list of models (d6 itself skips the families that were seen small)."""
    fam = {m: m for m in ms}
    f = lambda sel, lang=False: S.coef(D, sel, fam, [nll, tok], ["nll", "tokens"], lang)
    wo = {g: float(S.regress([m for m in ms if m != g], 0, D, [nll, tok])[0]) for g in ms}
    r = dict(f(ms), without_model=wo, without_model_interval={g: f([m for m in ms if m != g])["nll"] for g in ms if full})
    c = r["nll"]
    v = "підтверджено" if c["lo"] > 0 and min(wo.values()) > 0 else "спростовано" if c["hi"] * np.log(2) < 0.05 else "невизначено"
    r["with_language"] = f(ms, True)
    if v == "підтверджено" and not r["with_language"]["nll"]["lo"] > 0:
        v += " (не відокремлено від самої мови)"
    r["verdict"] = v if len(ms) == 6 else f"проміжний ({len(ms)} моделей із 6): {v}"
    r["weaker_than_half_of_D6"] = bool(c["hi"] < HALF)
    return r


def level_rule(D, ms):
    v = np.stack([np.mean([D[m][x] for x in L], 0) for m in ms])
    r = dict(S.boot(v, np.array(ms)), by_model={m: A.ci(v[i]) for i, m in enumerate(ms)}, t_interval=t_ci(v[:, 0]))
    t = r["t_interval"]
    q = ("мала, але є" if t["lo"] > 0 else "немає або мала") if t["hi"] < 0.10 else "є" if t["lo"] > 0 else "невизначено"
    r["verdict"] = q if len(ms) == 6 else f"проміжний ({len(ms)} моделей із 6): {q}"
    return r


def t_ci(x):
    x = np.asarray(x, float)
    if len(x) < 2:
        return dict(point=float(x.mean()), lo=float("nan"), hi=float("nan"))
    h = T975[len(x) - 1] * x.std(ddof=1) / np.sqrt(len(x))
    return dict(point=float(x.mean()), lo=float(x.mean() - h), hi=float(x.mean() + h))


def three_way(c, margin, more, less):
    return "такий самий" if -margin < c["lo"] and c["hi"] < margin else more if c["lo"] > 0 else less if c["hi"] < 0 else "невизначено"


def interaction(D, nll, tok, pairs):
    """delta ~ model + lnNLL + lnNLL*(large) + tokens + tokens*(large) over both members of the pairs."""
    y, X, k = [], [], 0
    for p in pairs:
        for big, m in enumerate(p):
            c = lambda v: np.array(v) - np.mean(v)
            n = c([nll[m][x] for x in L])
            y.append(c([D[m][x][0] for x in L]))
            t = c([tok[m][x] for x in L])
            X.append(np.stack([n, n * big, t, t * big], 1))
    return np.linalg.lstsq(np.concatenate(X), np.concatenate(y), rcond=None)[0]


def compare(D, nll, tok, pairs):
    n = len(pairs)
    lev = {b: A.ci(np.mean([D[b][x] - D[s][x] for x in L], 0)) for s, b in pairs}
    r = dict(level_by_pair=lev, level=t_ci([v["point"] for v in lev.values()]))
    full = interaction(D, nll, tok, pairs)
    if n > 2:       # jackknife over pairs, t with n - 1 degrees of freedom
        jk = np.array([interaction(D, nll, tok, [q for q in pairs if q != p])[1] for p in pairs])
        ps = n * full[1] - (n - 1) * jk
        c = t_ci(ps)
        r["slope_change"] = dict(point=float(full[1]), lo=float(full[1] + c["lo"] - c["point"]), hi=float(full[1] + c["hi"] - c["point"]), slope_small=float(full[0]), slope_large=float(full[0] + full[1]))
    # same ids in a pair: the regressor of tokens is the same, its coefficient may change with size, so both differences are cleaned of it;
    # one permutation of the languages for all pairs (their language patterns are alike), all 5040
    c = lambda v: np.array(v) - np.mean(v)
    dy, dx, tk = (np.stack([c([f(b, x, s) for x in L]) for s, b in pairs]) for f in (lambda m, x, s: D[m][x][0] - D[s][x][0], lambda m, x, s: nll[m][x] - nll[s][x], lambda m, x, s: tok[m][x]))
    ry, rx = (v - tk * (v * tk).sum() / (tk * tk).sum() for v in (dy, dx))
    den = (rx * rx).sum()
    beta = float((rx * ry).sum() / den)
    G = rx.T @ ry                                                                  # G[i, j]: language i of dx with language j of dy, summed over pairs
    stat = G[np.arange(7), PERM].sum(1)
    p = float((stat >= (rx * ry).sum() - 1e-12).mean())
    r["change_follows_nll"] = dict(beta=beta, p_perm=p, by_pair={b: float((rx[i] * ry[i]).sum() / (rx[i] ** 2).sum()) for i, (_, b) in enumerate(pairs)}, spread_dx={b: float(dx[i].std()) for i, (_, b) in enumerate(pairs)},
                                   verdict="підтверджено" if p < 0.05 and beta > 0 else "не підтверджено")
    v = three_way(r["level"], 0.10, "більший", "менший")
    r["level_verdict"] = v if n == len(PAIRS) else f"проміжний ({n} пар із {len(PAIRS)}): {v}"
    if "slope_change" in r:
        v = three_way(r["slope_change"], 0.35, "крутіший", "пологіший")
        r["slope_verdict"] = v if n == len(PAIRS) else f"проміжний ({n} пар із {len(PAIRS)}): {v}"
    return r


def load(names, dirs, sub="data"):
    rng = np.random.default_rng(S.SEED)
    A.draws(rng)
    C = A.draws(rng)                                                              # the NTREX draws of bits_support.main
    ch = json.loads((S.OUT / "ids_meta.json").read_text())["chars"]["ntrex"]
    D, N, same, nll, tok, info = {}, {}, {}, {}, {}, {}
    I = {k: A.SUMS.index(k) for k in A.SUMS}
    for name in names:
        d = next((p for q in dirs for p in sorted((q / sub).glob(f"{name}.*32")) if (p / "windows.csv").exists()), None)
        if d is None:
            continue
        m = A.Model(d)
        en = m.S["ntrex", "a", "eng", "", "u16"]
        for x in L:
            if ("ntrex", "a", x, "", "u16") not in m.S:
                continue
            xx = m.S["ntrex", "a", x, "", "u16"]
            v, ex = S.delta16(m, "ntrex", x, C)
            D.setdefault(name, {})[x] = v
            noise = 0.5 * np.log2((1 - m.p2["ntrex", x]) / (1 - m.p2["ntrex", "eng"])) if ("ntrex", x) in m.p2 and ("ntrex", "eng") in m.p2 else np.nan
            N.setdefault(name, {})[x] = v - noise
            same.setdefault(name, {})[x] = S.delta16(m, "ntrex", x, C, True)[0]
            lc = lambda k: float(np.log(xx[I[k]].sum() / sum(ch[x])) - np.log(en[I[k]].sum() / sum(ch["eng"])))
            nll.setdefault(name, {})[x], tok.setdefault(name, {})[x] = lc("nfp"), lc("n")
            info[name, x] = dict(outside=ex, noise=noise, aligned=float(S.delta16b(m, "ntrex", x, C)[0]), kl_en=en[I["kl"]].sum() / en[I["n"]].sum(), kl=xx[I["kl"]].sum() / xx[I["n"]].sum())
    return D, N, same, nll, tok, info


def main():
    D, N, same, nll, tok, info = load([p.name.rsplit(".", 1)[0] for p in sorted((OUT / "data").glob("*.legacy32"))] + [s for s, _ in PAIRS], [OUT, A.RES, S.OUT])
    full = {m for m in D if len(D[m]) == 7}
    rows = [[m, x, *(f"{A.ci(D[m][x])[k]:.4f}" for k in ("point", "lo", "hi")), int(i["outside"]), f"{i['aligned']:.4f}", f"{i['noise']:.4f}", f"{same[m][x][0]:.4f}", f"{i['kl_en']:.6g}", f"{i['kl']:.6g}", f"{tok[m][x]:.4f}", f"{nll[m][x]:.4f}"]
            for (m, x), i in info.items() if m not in SMALL]
    A.write_csv(OUT / "delta.csv", ["model", "lang", "delta", "lo", "hi", "outside_grid", "delta_aligned_positions", "delta_equal_logit_noise", "delta_same_text", "kl16_eng", "kl16_lang", "ln_tokens_per_char_vs_eng", "ln_nll_per_char_vs_eng"], rows)
    six = [m for m in SIX if m in full]
    miss = {m: "немає" if m not in D else f"неповна: {sorted(D[m])}" for m in (*SIX, *SMALL) if m not in full}
    print("ЧОГО НЕМАЄ АБО НЕПОВНЕ:", miss or "нічого")
    V = dict(models=six, missing_or_incomplete=miss)
    if len(six) >= 3:
        V["V1_slope"], V["V1_slope_noise_removed"] = slope_rule(D, nll, tok, six, True), slope_rule(N, nll, tok, six)
        V["V1_nll_spread"] = {m: float(np.std([nll[m][x] for x in L])) for m in six}
        V["V2_level"], V["V2_level_same_text"] = level_rule(D, six), level_rule(same, six)
    pr = [p for p in PAIRS if p[0] in full and p[1] in full]
    if len(pr) >= 2:
        V["V3_V4_small_from_other_cards"] = compare(D, nll, tok, pr)
        E = load(SMALL, [OUT], "data_small")                                       # amendment V-2: the small models again on the card of the large ones
        if all(len(E[0].get(p[0], {})) == 7 for p in pr):
            merge = lambda big, sm: {**big, **sm}
            DD, NN, TT = merge(D, E[0]), merge(nll, E[3]), merge(tok, E[4])
            V["V3_V4_small_vs_large"] = compare(DD, NN, TT, pr)
            V["small_shift_between_cards"] = {m: {x: float(E[0][m][x][0] - D[m][x][0]) for x in L} for m in E[0]}
            D, nll, tok = DD, NN, TT
        else:
            print("МАЛІ НА L40S: неповні, головного V3/V4 немає")
        if len(pr) == 4:
            V["V3_V4_without_olmo"] = compare(D, nll, tok, [p for p in pr if p[1] != "olmo-2-13b"])      # its small model was measured in fp32
    V["V5_forecast"] = {m: dict(mean_abs_error=float(np.mean([abs(FORECAST * nll[m][x] - D[m][x][0]) for x in L])), always_median=float(np.mean([abs(0.186 - D[m][x][0]) for x in L])),
                                dearest_language_named=max(L, key=lambda x: nll[m][x]) == max(L, key=lambda x: D[m][x][0])) for m in sorted(full) if m not in SMALL}
    for v in V["V5_forecast"].values():
        v["label"] = "вкладається" if v["mean_abs_error"] <= 0.10 else "груба" if v["mean_abs_error"] < v["always_median"] else "не вкладається"
    (OUT / "verdicts.json").write_text(json.dumps(V, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(V, indent=1, ensure_ascii=False))


def reduce(raw):
    """RAW/<model>.legacy32 -> data/ of this study, only for its own models and only if the gate of the model holds (PLAN.md, section 4). bits_analyze.py reduce would write into the closed studies."""
    for d in sorted(pathlib.Path(raw).glob("*.legacy32")):
        name = d.name.rsplit(".", 1)[0]
        corpora = ["ntrex", *(["wmt24pp"] if name in TRIO else [])]
        if name not in {*ALLOWED, *SMALL, *TRIO} or not all((d / f"{c}_{x}.npz").exists() for c in corpora for x in ("eng", *L)):
            print("skipped", name)
            continue
        bad, runs = [], json.loads((d / "meta.json").read_text())["runs"]
        for c, x in ((c, x) for c in corpora for x in ("eng", *L)):
            k, n = {}, {}
            for r in csv.DictReader(open(d / f"{c}_{x}.csv")):
                k[r["scheme"]], n[r["scheme"]] = k.get(r["scheme"], 0) + float(r["kl_sum"]), n.get(r["scheme"], 0) + int(r["n"])
            y = [k[f"u{q}"] / n[f"u{q}"] for q in S.GRID]
            e = runs[f"{c}_{x}"]
            ok = e["windows"] == 32 and e["eager_mean_kl"] <= 1e-8 and abs(k["noq"] / k["u16"]) <= 1e-6 and all(np.diff(y) < 0)
            print(f"{name} {c} {x}: eager KL {e['eager_mean_kl']:.1e}, noq/KL16 {k['noq'] / k['u16']:.1e}, KL {y[0]:.4g} ... {y[-1]:.4g} {'ok' if ok else 'FAIL'}")
            bad += [] if ok else [f"{c} {x}"]
        if bad:
            print("GATE FAILED", name, bad)
            continue
        A.reduce_model(d, OUT / ("data_small" if name in SMALL else "data_9b" if name in TRIO else "data") / d.name)
        print("GATE PASS", name)


def reduce_rotations(raw):
    """RAW/<model of the trio>.legacy32.rotpre{1,2} -> data_9b/, NTREX in four languages, five levels (request of core, 23 Dec); same gate as reduce. All six or none."""
    ds = [pathlib.Path(raw) / f"{m}.legacy32.rotpre{r}" for m in TRIO for r in (1, 2)]
    bad = []
    for d in ds:
        runs = json.loads((d / "meta.json").read_text())["runs"]
        for x in ("eng", "ukr", "pol", "bul"):
            k, n = {}, {}
            for r in csv.DictReader(open(d / f"ntrex_{x}.csv")):
                k[r["scheme"]], n[r["scheme"]] = k.get(r["scheme"], 0) + float(r["kl_sum"]), n.get(r["scheme"], 0) + int(r["n"])
            y = [k[f"u{q}"] / n[f"u{q}"] for q in (8, 11, 16, 23, 32)]
            e = runs[f"ntrex_{x}"]
            ok = e["windows"] == 32 and e["eager_mean_kl"] <= 1e-8 and abs(k["noq"] / k["u16"]) <= 1e-6 and all(np.diff(y) < 0)
            print(f"{d.name} {x}: eager KL {e['eager_mean_kl']:.1e}, noq/KL16 {k['noq'] / k['u16']:.1e} {'ok' if ok else 'FAIL'}")
            bad += [] if ok else [(d.name, x)]
    if bad:
        print("GATE FAILED", bad)
        return
    for d in ds:
        A.reduce_model(d, OUT / "data_9b" / d.name)
    print("GATE PASS rotations")


def small():
    ms = ["gemma-3-4b-pt", "qwen3-1.7b", "falcon3-3b", "olmo-2-1b", "phi-4-mini"]
    D, N, same, nll, tok, _ = load(ms, [A.RES, S.OUT])
    r = slope_rule(D, nll, tok, ms)
    q = lambda c: "{point:+.2f} [{lo:+.2f}, {hi:+.2f}]".format(**c)
    print("slope", r["verdict"], q(r["nll"]), "with language", q(r["with_language"]["nll"]), {k: round(v, 2) for k, v in r["without_model"].items()})
    lv = level_rule(D, ms)
    print("level", lv["verdict"], q(lv), {k: round(v["point"], 2) for k, v in lv["by_model"].items()})
    c = lambda T: np.concatenate([np.array([T[m][x] if np.isscalar(T[m][x]) else T[m][x][0] for x in L]) - np.mean([T[m][x] if np.isscalar(T[m][x]) else T[m][x][0] for x in L]) for m in ms])
    X = np.stack([c(nll), c(tok)], 1)
    b = np.linalg.lstsq(X, c(D), rcond=None)[0]
    print("coefficients", b, "residual sd", np.sqrt(((c(D) - X @ b) ** 2).sum() / (35 - 5 - 2)), "sd of ln NLL inside a model", {m: round(float(np.std([nll[m][x] for x in L])), 2) for m in ms})


def selftest(reps=60):
    rng = np.random.default_rng(5)
    small_names = [s for s, _ in PAIRS]
    D0, _, _, nll0, tok0, _ = load(small_names + ["phi-4-mini", "smollm3-3b"], [A.RES, S.OUT])
    donor = dict(zip(SIX, ("gemma-3-4b-pt", "phi-4-mini", "olmo-2-1b", "qwen3-1.7b", "falcon3-3b", "phi-4-mini")))
    ln = {x: np.mean([nll0[m][x] for m in nll0]) for x in L}
    bias = dict(zip(L, (-0.12, 0.05, 0.03, 0.0, 0.0, 0.10, -0.06)))
    draws = 401
    sd = float((sys.argv[2:] or ["0.12"])[0])
    for shrink in (1.0, 0.5):                              # large models know the languages twice better: half of the spread of ln NLL
        for tag, b, bt, lang, lev, g in (("nothing, level 0", 0, 0, 0, 0.0, 0), ("tokens change", 0, 0, 0, 0.2, -0.3), ("languages change", 0, 0, 2, 0.2, 0), ("nothing, level 0.2", 0, 0, 0, 0.2, 0), ("language only", 0, 0, 1, 0.2, 0), ("tokens only", 0, -0.3, 0, 0.2, 0), ("slope 0.35", 0.35, -0.3, 0, 0.2, 0), ("slope 0.69", 0.69, -0.4, 0, 0.2, 0)):
            out = []
            for _ in range(reps):
                D, nll, tok = {}, {}, {}
                moved = dict(zip(L, rng.normal(0, 0.1, 7)))          # lang 2: the change with size has a part common to the language in every pair
                for m in (*SIX, *small_names):
                    src = donor.get(m, m)
                    s = shrink if m in SIX else 1.0
                    nll[m] = {x: s * (nll0[src][x] + (rng.normal(0, 0.08) if m in SIX else 0)) for x in L}
                    tok[m] = tok0[src]
                    base = lev + rng.normal(0, sd)
                    k = np.mean(list(nll[m].values())); t = np.mean(list(tok[m].values()))
                    D[m] = {x: base + b * (nll[m][x] - k) + (bt + g * (m in SIX)) * (tok[m][x] - t) + (lang == 1) * bias[x] + (lang == 2 and m in SIX) * moved[x] + rng.normal(0, 0.09) + np.r_[0, rng.normal(0, 0.03, draws - 1)] for x in L}
                r = quick(D, nll, tok)
                lv = level_rule(D, SIX)["verdict"]
                cm = compare(D, nll, tok, PAIRS)
                out.append([r["v"].startswith("підтверджено"), r["v"] == "підтверджено", r["v"] == "спростовано", lv in ("є", "мала, але є"), "мала" in lv,
                            cm["level_verdict"] in ("більший", "менший"), cm["level_verdict"] == "такий самий", cm["slope_verdict"] in ("крутіший", "пологіший"), cm["slope_verdict"] == "такий самий", cm["change_follows_nll"]["verdict"] == "підтверджено", r["hi"] < HALF])
            o = np.mean(np.array(out, float), 0)
            print(f"spread x{shrink} {tag:20s} V1 yes {o[0]:.2f} (also with languages {o[1]:.2f}) no {o[2]:.2f} | V2 surcharge {o[3]:.2f} none {o[4]:.2f} | V3 level differs {o[5]:.2f} same {o[6]:.2f} | slope differs {o[7]:.2f} same {o[8]:.2f} | V4 {o[9]:.2f} | V1 weaker than half {o[10]:.2f}", flush=True)


def quick(D, nll, tok, nb=300):
    """slope_rule with fewer draws and a vectorized fit (selftest only)."""
    rng = np.random.default_rng(1)
    c = lambda v: v - v.mean(-1, keepdims=True)
    Y = c(np.stack([[D[m][x] for x in L] for m in SIX]).transpose(0, 2, 1)).transpose(0, 2, 1)       # model, lang, draw
    X = np.stack([c(np.array([[t[m][x] for x in L] for m in SIX])) for t in (nll, tok)], -1)
    E = np.eye(7)[:, 1:] - np.eye(7)[:, 1:].mean(0)

    def fit(sel, w, lang):
        x = np.concatenate([np.concatenate([X[i], E], 1) if lang else X[i] for i in sel])
        return np.linalg.lstsq(x, np.concatenate([Y[i, :, w] for i in sel]), rcond=None)[0][0]
    ci = {}
    picks = rng.integers(0, 6, (nb, 6))
    for lang in (False, True):
        q = [fit(p, 1 + k % (Y.shape[2] - 1), lang) for k, p in enumerate(picks) if len(set(p)) > 1]
        ci[lang] = np.percentile(q, [2.5, 97.5])
    wo = min(fit([i for i in range(6) if i != j], 0, False) for j in range(6))
    v = "підтверджено" if ci[False][0] > 0 and wo > 0 else "спростовано" if ci[False][1] * np.log(2) < 0.05 else "невизначено"
    if v == "підтверджено" and not ci[True][0] > 0:
        v += " (не відокремлено від самої мови)"
    return dict(v=v, hi=ci[False][1])


if __name__ == "__main__":
    if sys.argv[1:2] == ["reduce"]:
        reduce(sys.argv[2])
    else:
        {"selftest": selftest, "small": small}.get((sys.argv[1:] or [""])[0], main)()
