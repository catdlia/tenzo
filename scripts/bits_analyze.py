#!/usr/bin/env python3
"""Analysis of the bits study (results/2026-12-22_bits/PLAN.md, sections 3, 4, 8).

    python scripts/bits_analyze.py reduce  --raw RAW_DIR            # per-token npz (outside git) -> results/2026-12-22_bits/data/<model>/*.csv
    python scripts/bits_analyze.py verdict                          # CSV -> gates, tables, verdicts.json (10 000 bootstrap draws, seed 0)
    python scripts/bits_analyze.py selftest                         # synthetic data with a known delta
"""
import argparse
import csv
import json
import pathlib
import shutil
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
ROOT = pathlib.Path(__file__).resolve().parents[1]
RES = ROOT / "results/2026-12-22_bits"
NWS = dict(flores=32, ntrex=32, flores48=48, wmt24pp=32)
B, SEED, NW, FIRST = 10000, 0, 32, 8     # FIRST: variant (b) drops the first 8 scored positions
TARGETS = (16, 8, 4)
SUMS = ("n", "kl", "dh", "ek", "ev", "top1", "nfp", "nq")
T975 = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365}   # t(0.975, F - 1) by F


def b_at(*a):
    from bits_measure import b_at as f
    return f(*a)


# ---------------------------------------------------------------- reduce
def write_csv(path, header, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def fmt(x):
    return f"{x:.9g}"


def reduce_model(src, dst):
    """windows.csv: variant a = all scored positions, b = positions FIRST..min(n_EN, n_lang) of a window pair (EN has one b row set per partner language).
    bins.csv: EN and UK sums per entropy decile (edges from the pooled tokens of the variant)."""
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copy(src / "meta.json", dst / "meta.json")
    if (src / "lstar.json").exists():
        shutil.copy(src / "lstar.json", dst / "lstar.json")
    rows, bins, tail = [], [], []
    for corpus in NWS:
        D = {p.stem.split("_")[1]: dict(np.load(p)) for p in sorted(src.glob(f"{corpus}_*.npz"))}
        if "eng" not in D:
            continue
        nw = int(D["eng"]["window"].max()) + 1
        count = {s: np.bincount(d["window"][d["pos"] >= 0], minlength=nw) for s, d in D.items()}

        def add(variant, lang, partner, mask):
            d = D[lang]
            w = d["window"][mask]
            n = np.bincount(w, minlength=nw)
            cols = [d[k][:, mask] for k in ("kl", "dh_rel", "ek", "ev", "top1")] + [np.broadcast_to(-d["lp_fp"], d["lp"].shape)[:, mask], -d["lp"][:, mask]]
            for j, s in enumerate(d["schemes"]):
                sums = [np.bincount(w, weights=c[j].astype(np.float64), minlength=nw) for c in cols]
                rows.extend([corpus, variant, lang, partner, s, i, n[i], *(fmt(x[i]) for x in sums)] for i in range(nw))

        masks = {}
        for lang, d in D.items():
            add("a", lang, "", d["pos"] >= 0)
            if lang == "eng":
                continue
            lim = np.minimum(count["eng"], count[lang])
            for side in ("eng", lang):
                m = (D[side]["pos"] >= FIRST) & (D[side]["pos"] < lim[D[side]["window"]])
                masks[lang, side] = m
                add("b", side, lang, m)
        if corpus != "flores48" and "ukr" in D:
            for variant in "ab":
                m = {s: (D[s]["pos"] >= 0) if variant == "a" else masks["ukr", s] for s in ("eng", "ukr")}
                edges = np.quantile(np.concatenate([D[s]["ent"][m[s]] for s in m]), np.linspace(0, 1, 11)[1:-1])
                for s in m:
                    d = D[s]
                    g = np.searchsorted(edges, d["ent"][m[s]]) + 10 * d["window"][m[s]].astype(int)
                    n = np.bincount(g, minlength=10 * nw)
                    for j, sch in enumerate(d["schemes"]):
                        if sch[0] == "u":
                            k = np.bincount(g, weights=d["kl"][j, m[s]], minlength=10 * nw)
                            bins.extend([corpus, variant, s, sch, i // 10, i % 10, n[i], fmt(k[i])] for i in range(10 * nw) if n[i])
        for lang, d in D.items():
            m = d["pos"] >= 0
            for j, sch in enumerate(d["schemes"]):
                k = np.sort(d["kl"][j, m])[::-1]
                if k.sum() > 0:
                    tail.append([corpus, lang, sch, m.sum(), fmt(k[: max(1, len(k) // 100)].sum() / k.sum()), fmt(np.median(k)), fmt(d["var"][j, m].mean(dtype=np.float64)), fmt(d["ent"][m].mean(dtype=np.float64)),
                                 fmt(d["gap"][m].mean(dtype=np.float64)), fmt(-d["lp_fp"][m].mean()), fmt(-d["lp"][j, m].mean()), fmt(d["p2"][m].mean(dtype=np.float64)) if "p2" in d else ""])
    write_csv(dst / "windows.csv", ["corpus", "variant", "lang", "partner", "scheme", "window", *SUMS], rows)
    write_csv(dst / "bins.csv", ["corpus", "variant", "lang", "scheme", "window", "bin", "n", "kl"], bins)
    write_csv(dst / "tokens_summary.csv", ["corpus", "lang", "scheme", "n", "kl_share_top1pct_tokens", "kl_median_token", "half_var_mean", "entropy_mean", "gap_mean", "nll_fp", "nll_q", "p2_mean"], tail)


# ---------------------------------------------------------------- data
class Model:
    def __init__(self, d):
        self.meta = json.loads((d / "meta.json").read_text())
        self.name, self.family, self.pool = self.meta["model"], self.meta["family"], bool(self.meta["pool"])
        self.S = {}
        for r in csv.DictReader(open(d / "windows.csv")):
            k = (r["corpus"], r["variant"], r["lang"], r["partner"], r["scheme"])
            if k not in self.S:
                self.S[k] = np.zeros((len(SUMS), NWS[r["corpus"]]))
            self.S[k][:, int(r["window"])] = [float(r[c]) for c in SUMS]
        self.bins = {}
        for r in csv.DictReader(open(d / "bins.csv")):
            a = self.bins.setdefault((r["corpus"], r["variant"], r["lang"], r["scheme"]), np.zeros((2, NW, 10)))
            a[:, int(r["window"]), int(r["bin"])] = float(r["n"]), float(r["kl"])
        self.star = json.loads((d / "lstar.json").read_text()) if (d / "lstar.json").exists() else {}
        self.levels = sorted(int(k[4][1:]) for k in self.S if k[:3] == ("flores", "a", "eng") and k[4][0] == "u")
        self.noise256 = False
        self.p2 = {}
        if (d / "tokens_summary.csv").exists():
            for r in csv.DictReader(open(d / "tokens_summary.csv")):
                if r["p2_mean"]:
                    self.p2[r["corpus"], r["lang"]] = float(r["p2_mean"])
        self._average_rotations(d)

    def _average_rotations(self, d):
        """Amendment B-A1: levels measured with several rotations get the mean of their window sums (languages that have every replicate only)."""
        self.A, self.binsA, self.rep = dict(self.S), dict(self.bins), set()
        reps = [Model(x) for x in sorted(d.parent.glob(d.name + ".rot[0-9]*")) if ".rot" not in d.name]
        self.n_rot = 1 + len(reps)
        for x in reps:
            self.p2 = {**x.p2, **self.p2}
        if reps:
            common = set.intersection(*(set(x.S) for x in reps)) & set(self.S)
            self.rep = {(k[0], k[2]) for k in common if k[2] != "eng" and k[4] == "u16"}
            for k in common:
                if k[4][0] == "u":
                    self.A[k] = np.mean([x.S[k] for x in (self, *reps)], 0)
            for k in set.intersection(*(set(x.bins) for x in reps)) & set(self.bins):
                self.binsA[k] = np.mean([x.bins[k] for x in (self, *reps)], 0)

    def key(self, corpus, var, lang, other):
        """variant b: both sides of the (EN, other) pair are cut to the same positions."""
        return (corpus, var, lang, "" if var == "a" else other)

    def has(self, corpus, lang):
        return (corpus, "a", lang, "", "u16") in self.S

    def mean(self, corpus, var, lang, other, scheme, C, col="kl", per="n", rot0=False):
        """C: window draws of this corpus. Averaged over rotations where the (corpus, other) pair has them, unless rot0."""
        s = (self.A if (corpus, other) in self.rep and not rot0 else self.S)[(*self.key(corpus, var, lang, other), scheme)]
        return (C @ s[SUMS.index(col)]) / (C @ s[SUMS.index(per)])

    def lv(self, corpus):
        """Common levels of the corpus: L* (rule B3) and a noisy L=256 are left out; every rotation must have a level that is averaged, others stay on rotation 0."""
        have = sorted(int(k[4][1:]) for k in self.S if k[:3] == (corpus, "a", "eng") and k[4][0] == "u")
        if corpus != "flores":
            have = [x for x in have if x in (8, 11, 16, 23, 32)]
        return [x for x in have if not (x == 256 and self.noise256)]

    def curve(self, var, lang, other, C, corpus="flores", rot0=False):
        lv = [x for x in self.lv(corpus) if (corpus, "a", lang, "", f"u{x}") in self.S]
        return lv, np.stack([self.mean(corpus, var, lang, other, f"u{x}", C, rot0=rot0) for x in lv], -1)

    def delta(self, var, lang, target, C, corpus="flores", rot0=False, per_text=False):
        lv, en = self.curve(var, "eng", lang, C, corpus, rot0)
        _, xx = self.curve(var, lang, lang, C, corpus, rot0)
        if per_text:
            n = [self.S[(*self.key(corpus, var, s, lang), "u16")][0] for s in ("eng", lang)]
            xx = xx * ((C @ n[1]) / (C @ n[0]))[..., None]
        return delta(lv, en, xx, target)

    def delta_std(self, var, target, C, corpus):
        lv = self.lv(corpus)
        n = {s: self.bins[corpus, var, s, "u16"][0] for s in ("eng", "ukr")}
        keep = (n["eng"].sum(0) >= 30) & (n["ukr"].sum(0) >= 30)
        cn = {s: C @ n[s][:, keep] for s in n}
        w = sum(cn[s] / cn[s].sum(-1, keepdims=True) for s in n)
        w /= w.sum(-1, keepdims=True)
        cur = {s: np.stack([(w * (C @ self.binsA[corpus, var, s, f"u{x}"][1][:, keep]) / np.maximum(cn[s], 1e-9)).sum(-1) for x in lv], -1) for s in n}
        drop = 1 - sum(n[s][:, keep].sum() for s in n) / sum(n[s].sum() for s in n)
        return delta(lv, cur["eng"], cur["ukr"], target)[0], drop


def delta(levels, en, xx, target):
    bits = np.log2(levels)
    t = en[..., levels.index(target)]
    be, _ = b_at(t, bits, np.log(en))
    bx, ex = b_at(t, bits, np.log(xx))
    bad = (bx < bits[0] - 1) | (bx > bits[-1] + 1)
    return np.where(bad, np.nan, bx - be), ex


# ---------------------------------------------------------------- bootstrap
def draws(rng, NW=NW):
    """[1 + B, NW] window counts; row 0 is the full sample."""
    idx = rng.integers(0, NW, (B, NW))
    C = np.zeros((B + 1, NW))
    C[0] = 1
    np.add.at(C, (np.repeat(np.arange(1, B + 1), NW), idx.ravel()), 1)
    return C


def ci(x):
    x = np.asarray(x)
    b = x[1:][np.isfinite(x[1:])]
    lo, hi = np.percentile(b, [2.5, 97.5]) if len(b) else (np.nan, np.nan)
    return dict(point=float(x[0]), lo=float(lo), hi=float(hi))


class Pool:
    """Mean of family means; replicate r resamples families (same draw for every statistic) and uses window draw r for all models."""

    def __init__(self, models, seed=SEED):
        self.fams = sorted({m.family for m in models})
        self.models = models
        rng = np.random.default_rng(seed + 1)
        self.pick = rng.integers(0, len(self.fams), (B, len(self.fams)))

    def __call__(self, vals):
        """vals: {model name: [1 + B]}; NaN models are dropped per replicate."""
        with np.errstate(all="ignore"):
            F = np.stack([np.nanmean(np.stack([vals[m.name] for m in self.models if m.family == f]), 0) for f in self.fams], -1)
            out = np.empty(B + 1)
            out[0] = np.nanmean(F[0])
            out[1:] = np.nanmean(np.take_along_axis(F[1:], self.pick, 1), 1)
        r = ci(out)
        f0 = F[0][np.isfinite(F[0])]
        if len(f0) in T975:
            h = T975[len(f0)] * f0.std(ddof=1) / np.sqrt(len(f0))
            r.update(t_lo=float(f0.mean() - h), t_hi=float(f0.mean() + h))
        r.update(families=len(f0), by_family={f: float(x) for f, x in zip(self.fams, F[0])})
        return r, out


def expci(r):
    return {k: float(np.exp(v)) if k in ("point", "lo", "hi", "t_lo", "t_hi") else v for k, v in r.items() if k != "by_family"}


# ---------------------------------------------------------------- rules
def v_b1(lo, hi, share):
    if hi < 0.1:
        return "спростовано" + (" (різниця є, але менша за 0.1 біта)" if lo > 0 else "")
    return "підтверджено" if lo > 0 and share >= 0.75 else "невизначено"


def both(a, b, robust=""):
    """The verdict of variant (a), qualified when variant (b) disagrees."""
    return a if a == b else f"залежить від позицій: усі — {a}; вирівняні — {b}"


def gates(m):
    C = np.ones((1, NW))
    g = {}
    for lang in sorted({k[2] for k in m.S if k[0] == "flores"}):
        lv, c = m.curve("a", lang, lang, C, rot0=True)
        c = dict(zip(lv, c[0]))
        e = dict(lang=lang)
        f = lambda s: float(m.mean("flores", "a", lang, lang, s, C)[0]) if ("flores", "a", lang, "", s) in m.S else None
        e["fp"], e["noq"] = f("fp"), f("noq")
        e["noq_over_u16"] = e["noq"] / c[16] if e["noq"] is not None else None
        e["u4_over_u256"] = c[4] / c[256] if 256 in c else None
        e["u64_over_u256"] = c[64] / c[256] if 256 in c else None
        e["nonmonotone"] = [f"{a}->{b}: {c[b] / c[a]:.3f}" for a, b in zip(lv, lv[1:]) if c[b] >= c[a]]
        e["G4_flag"] = any(c[b] > 1.05 * c[a] for a, b in zip(lv, lv[1:]) if a >= 4 and b <= 64)
        run = m.meta["runs"].get(f"flores_{lang}", {})
        e["eager_max_abs_dlp"], e["eager_mean_kl"] = run.get("eager_max_abs_dlp"), run.get("eager_mean_kl")
        e["noise256"] = bool(256 in c and (not 8 <= e["u64_over_u256"] <= 32 or (e["noq"] or 0) > 0.01 * c[256]))
        e["pass"] = bool((e["fp"] or 0) == 0 and (e["noq_over_u16"] or 0) <= 1e-3 and (e["eager_max_abs_dlp"] or 0) <= 1e-3 and abs(e["eager_mean_kl"] or 0) <= 1e-8)
        e["G3"] = None if e["u4_over_u256"] is None else bool(e["u4_over_u256"] >= 100)
        g[lang] = e
    return g


def analyze(models, out, words, say=print):
    rng = np.random.default_rng(SEED)
    CC = dict(flores=draws(rng), ntrex=draws(rng), flores48=draws(rng, 48))     # one window draw per corpus, shared by all models and languages
    V = dict(gates={}, models={})
    for m in models:
        V["gates"][m.name] = g = gates(m)
        m.noise256 = any(e["noise256"] for e in g.values())
        m.ok = all(g[s]["pass"] for s in ("eng", "ukr") if s in g)
        m.g4 = any(g[s]["G4_flag"] for s in ("eng", "ukr") if s in g)
        V["models"][m.name] = dict(family=m.family, pool=m.pool, gates_ok=m.ok, noise256=m.noise256, g4_flag=m.g4, rotations=m.n_rot)
    order = ["ukr", "deu", "pol", "ces", "bul", "tur", "ell"]
    D, tab = {}, []
    for m in models:
        for corpus, C in CC.items():
            for lang in order:
                if not (m.has(corpus, lang) and m.has(corpus, "eng")):
                    continue
                for var in "ab":
                    for t in TARGETS:
                        if t not in m.lv(corpus):
                            continue
                        d, ex = m.delta(var, lang, t, C, corpus)
                        D[corpus, m.name, lang, var, t] = d
                        q, dt = ci(d), m.delta(var, lang, t, C[:1], corpus, per_text=True)[0][0]
                        n = [m.S[(*m.key(corpus, "a", s, lang), "u16")][0].sum() for s in ("eng", lang)]
                        phi = float(n[1] / n[0])
                        kr = float(m.mean(corpus, var, lang, lang, f"u{t}", C[:1])[0] / m.mean(corpus, var, "eng", lang, f"u{t}", C[:1])[0])
                        noise = 0.5 * np.log2((1 - m.p2[corpus, lang]) / (1 - m.p2[corpus, "eng"])) if (corpus, lang) in m.p2 and (corpus, "eng") in m.p2 else np.nan
                        tab.append([corpus, m.name, m.family, int(m.pool), int(m.ok), lang, var, t, 1 + (m.n_rot - 1) * ((corpus, lang) in m.rep and t >= 8), *(f"{q[k]:.4f}" for k in ("point", "lo", "hi")),
                                    f"{ex[1:].mean():.4f}", f"{kr:.4f}", f"{0.5 * np.log2(kr):.4f}", f"{dt:.4f}", f"{noise:.4f}", f"{phi:.4f}", f"{phi * kr:.4f}", f"{phi * (np.log2(t) + q['point'] + 1) / (np.log2(t) + 1):.4f}"])
    write_csv(out / "delta.csv", ["corpus", "model", "family", "in_pool", "gates_ok", "lang", "variant", "target_L", "rotations", "delta", "lo", "hi", "extrapolated_share", "kl_ratio_per_token", "half_log2_kl_ratio", "delta_same_text",
                                  "delta_equal_logit_noise", "phi_tokens", "kl_ratio_same_text", "memory_tax"], tab)
    rows = []
    for corpus in ("ntrex", "flores"):
        C = CC[corpus]
        P = [m for m in models if m.pool and m.ok]
        for lang in order:
            have = [m for m in P if (corpus, m.name, lang, "a", 16) in D]
            if not have:
                continue
            pl = Pool(have)
            for var in "ab":
                for t in TARGETS:
                    if (corpus, have[0].name, lang, var, t) not in D:
                        continue
                    vals = {m.name: D[corpus, m.name, lang, var, t] for m in have}
                    e = pool_b1(pl, vals)
                    rows.append([corpus, lang, var, t, len(have), e["families"], *(f"{e.get(k, np.nan):.4f}" for k in ("point", "lo", "hi", "t_lo", "t_hi")), f"{e['share_positive']:.3f}", f"{e['share_families_positive']:.3f}",
                                 f"{e['sd_between_families']:.4f}", e["verdict"]])
                    if lang == "ukr" and t == 16:
                        e["leave_one_family_out"] = {f: sub_pool(have, vals, lambda m: m.family != f) for f in pl.fams}
                        e["without_qwen3"] = sub_pool(have, vals, lambda m: m.family != "Qwen3")
                        e["without_adapted"] = sub_pool(have, vals, lambda m: m.name not in ("mamaylm-9b", "bggpt-9b"))
                        e["without_g4_flagged"] = sub_pool(have, vals, lambda m: not m.g4)
                        V.setdefault("B1", {}).setdefault(corpus, {})[var] = e
        U = [m for m in P if (corpus, m.name, "ukr", "a", 16) in D]
        if U:
            corpus_rules(V, U, corpus, C, D)
    write_csv(out / "pool.csv", ["corpus", "lang", "variant", "target_L", "models", "families", "delta", "lo", "hi", "t_lo", "t_hi", "share_models_positive", "share_families_positive", "sd_between_families", "b1_rule_applied"], rows)
    P = [m for m in models if m.pool and m.ok]
    main = "ntrex" if "ntrex" in V.get("B1", {}) else "flores"
    for k in ("B1", "B2", "B5"):
        if k in V and len(V[k]) > 1:
            a, b = V[k]["ntrex"]["verdict"], V[k]["flores"]["verdict"]
            V[k]["verdict"] = a if a == b else f"залежить від корпусу: NTREX (головний) — {a}; FLORES — {b}"
        elif k in V:
            V[k]["verdict"] = f"лише {main}: " + V[k][main]["verdict"]
    U = [m for m in P if ("flores", m.name, "ukr", "a", 16) in D]
    if U:
        rules_b6_b7(V, U, CC["flores"], words)
    rule_b3(V, P, CC["ntrex"])
    for corpus in ("ntrex", "flores"):
        rule_b4(V, models, corpus, CC[corpus], D)
    metric_48(V, [m for m in models if m.ok and m.has("flores48", "ukr") and m.has("flores", "ukr")], CC, D)
    (out / "verdicts.json").write_text(json.dumps(V, indent=1, ensure_ascii=False, default=float) + "\n")
    for k, v in V.items():
        if isinstance(v, dict) and "verdict" in v:
            say(k, "—", v["verdict"])
    if "B7" in V:
        say("B7 —", {k: v["verdict"] for k, v in V["B7"].items()})
    return V


def pool_b1(pl, vals):
    e, _ = pl(vals)
    p = np.array([vals[m.name][0] for m in pl.models])
    f = np.array(list(e["by_family"].values()))
    e["share_positive"] = float((p > 0).sum() / np.isfinite(p).sum())
    e["share_families_positive"] = float((f > 0).sum() / np.isfinite(f).sum())
    e["sd_between_families"] = float(np.nanstd(f, ddof=1)) if len(f) > 1 else float("nan")
    e["verdict"] = v_b1(e["lo"], e["hi"], e["share_positive"])
    e["verdict_t"] = v_b1(e.get("t_lo", np.nan), e.get("t_hi", np.nan), e["share_positive"])
    return e


def sub_pool(have, vals, keep):
    sub = [m for m in have if keep(m)]
    if not sub:
        return None
    e = pool_b1(Pool(sub), {m.name: vals[m.name] for m in sub})
    return {k: e[k] for k in ("point", "lo", "hi", "share_positive", "verdict")}


def corpus_rules(V, U, corpus, C, D):
    """B1 wording, B2, B5 on one corpus."""
    PU = Pool(U)
    get = lambda lang, var, t: {m.name: D[corpus, m.name, lang, var, t] for m in U}
    b1 = V["B1"][corpus]
    txt = both(b1["a"]["verdict"], b1["b"]["verdict"])
    if b1["a"]["verdict_t"] != b1["a"]["verdict"]:
        txt += "; не витримує t-інтервалу"
    b1["verdict"] = ("" if len(U) >= 9 and len(PU.fams) >= 5 else f"проміжний, {len(U)} моделей: ") + txt
    # delta_UK against the mean of DE, PL, CS (B-A2 item 4), all four languages with the same set of rotations
    cmp = [m for m in U if all((corpus, m.name, x, "a", 16) in D for x in ("deu", "pol", "ces"))]
    if cmp:
        b1["ukr_minus_mean_deu_pol_ces"] = {}
        for var in "ab":
            vals = {}
            for m in cmp:
                r0 = not all((corpus, x) in m.rep for x in ("ukr", "deu", "pol", "ces"))
                d = {x: m.delta(var, x, 16, C, corpus, rot0=r0)[0] for x in ("ukr", "deu", "pol", "ces")}
                vals[m.name] = d["ukr"] - (d["deu"] + d["pol"] + d["ces"]) / 3
            e, _ = Pool(cmp)(vals)
            b1["ukr_minus_mean_deu_pol_ces"][var] = dict(e, models=len(cmp), by_model={k: float(x[0]) for k, x in vals.items()})
    # B2
    b2 = V.setdefault("B2", {})[corpus] = {}
    for var in "ab":
        q, _ = PU({m.name: get("ukr", var, 8)[m.name] - get("ukr", var, 16)[m.name] for m in U})
        q["verdict"] = "підтверджено" if -0.25 <= q["lo"] and q["hi"] <= 0.25 else "спростовано" if q["lo"] > 0.25 or q["hi"] < -0.25 else "невизначено"
        d16 = b1[var]["point"]
        if abs(d16) < 0.25:
            q["verdict"] += " (допуск більший за сам ефект)"
        q["relative_to_delta16"] = q["point"] / d16
        if corpus == "flores":
            r4, _ = PU({m.name: get("ukr", var, 4)[m.name] - get("ukr", var, 16)[m.name] for m in U})
            q["L4_minus_L16"] = {k: r4[k] for k in ("point", "lo", "hi")}
        b2[var] = q
    b2["verdict"] = both(b2["a"]["verdict"], b2["b"]["verdict"])
    # B5
    b5 = V.setdefault("B5", {})[corpus] = {}
    for var in "ab":
        lr = lambda m, col, s="u16": np.log(m.mean(corpus, var, "ukr", "ukr", s, C, col) / m.mean(corpus, var, "eng", "ukr", s, C, col))
        pd, xd = PU(get("ukr", var, 16))
        std = {m.name: m.delta_std(var, 16, C, corpus) for m in U}
        ps, xs = PU({k: v[0] for k, v in std.items()})
        e = dict(delta=pd, delta_std=ps, residual_share=ci(xs / xd), dropped_tokens=max(v[1] for v in std.values()))
        logs = {}
        for tag, col in (("r_h", "dh"), ("r_KL", "kl"), ("r_K", "ek"), ("r_V", "ev")):
            q, x = PU({m.name: lr(m, col) for m in U})
            e[tag], logs[tag] = expci(q), x
        e["share_h"] = ci(logs["r_h"] / logs["r_KL"])
        s, sh, rh = e["residual_share"], e["share_h"], e["r_h"]
        e["bins"] = "зникає" if s["point"] <= 0.25 and s["hi"] <= 0.5 else "лишається" if s["point"] >= 0.75 and s["lo"] >= 0.5 else "частково"
        e["error"] = "менша" if rh["hi"] < 1 else "однакова" if sh["hi"] <= 0.25 else "більша" if sh["lo"] > 0.25 and rh["lo"] > 1 else "невизначена"
        if not pd["lo"] > 0:
            e["verdict"] = "немає що пояснювати (delta_UK не відрізняється від 0)"
        elif e["error"] in ("однакова", "менша") and e["bins"] == "зникає":
            e["verdict"] = "чутливість виходу"
        elif e["error"] == "більша":
            e["verdict"] = "шум у самому кеші" if max(e["r_K"]["lo"], e["r_V"]["lo"]) > 1.1 else "шум підсилює мережа"
        else:
            e["verdict"] = "змішано"
        b5[var] = e
    b5["verdict"] = both(b5["a"]["verdict"], b5["b"]["verdict"])
    c = b1.get("ukr_minus_mean_deu_pol_ces", {}).get("a")
    b1["may_say_ukrainian_needs_more_bits"] = bool(b1["verdict"] == "підтверджено" and "чутливість виходу" not in b5["verdict"] and c and c["lo"] > 0)


def rules_b6_b7(V, U, C, words):
    PU = Pool(U)
    wd = {s: np.array(words["flores"][s], float) for s in ("eng", "ukr")}
    e = {}
    for t in TARGETS:
        chg = {(m.name, s): (m.A if ("flores", "ukr") in m.rep else m.S)["flores", "a", s, "", f"u{t}"] for m in U for s in ("eng", "ukr")}
        rate = lambda m, s, den: (C @ chg[m.name, s][SUMS.index("top1")]) / (C @ (wd[s] if den == "w" else chg[m.name, s][0] if den == "n" else np.ones(NW)))
        with np.errstate(all="ignore"):
            x = {den: expci(PU({m.name: np.log(rate(m, "ukr", den) / rate(m, "eng", den)) for m in U})[0]) for den in "wnd"}
        e[f"L{t}"] = dict(per_word=x["w"], per_token=x["n"], per_window=x["d"], en_per_100_words={m.name: float(100 * rate(m, "eng", "w")[0]) for m in U}, uk_per_100_words={m.name: float(100 * rate(m, "ukr", "w")[0]) for m in U})
    q = list(e.values())
    v = "відчутніше" if all(x["per_word"]["lo"] > 1 for x in q) else "не відчутніше" if all(x["per_word"]["hi"] < 1.1 for x in q) else "невизначено"
    src = "через чутливість" if all(x["per_token"]["lo"] > 1 for x in q) else "лише через кількість токенів" if all(x["per_token"]["hi"] < 1.1 for x in q) else "джерело не встановлено"
    V["B6"] = dict(e, verdict=f"{v} ({src})")
    V["B7"] = {}
    for full in ("kivi2", "kivi4", "q4_0"):
        e = {}
        for var in "ab":
            vals = {}
            for m in U:
                s = scheme_name(m, "flores", full)
                if s:
                    vals[m.name] = np.log(m.mean("flores", var, "ukr", "ukr", s, C, rot0=True) / m.mean("flores", var, "eng", "ukr", s, C, rot0=True))
            if not vals:
                continue
            r = expci(Pool([m for m in U if m.name in vals])(vals)[0])
            r["by_model"] = {k: float(np.exp(x[0])) for k, x in vals.items()}
            r["verdict"] = "більше" if r["lo"] > 1 else "менше" if r["hi"] < 1 else "невизначено"
            e[var] = r
        if e:
            e["verdict"] = e["a"]["verdict"] if e["a"]["verdict"] == e["b"]["verdict"] else "знак не встановлено (залежить від позицій)"
            V["B7"][full] = e


def scheme_name(m, corpus, full):
    return next((k[4] for k in m.S if k[0] == corpus and (k[4] == full or (full == "q4_0" and k[4].startswith("ggml:q4_0:q4_0")))), None)


def rule_b3(V, P, C):
    b3 = {}
    for m in P:
        if not (m.has("ntrex", "ukr") and m.has("ntrex", "eng") and "ukr" in m.star):
            continue
        L = m.star["ukr"]["L"]
        e = dict(L_star=L, delta_flores_rot0=m.star["ukr"]["delta"])
        for var in "ab":
            en = m.mean("ntrex", var, "eng", "ukr", "u16", C, rot0=True)
            for tag, s in (("before", "u16"), ("after", f"u{L}")):
                e[f"{tag}_{var}"] = expci(ci(np.log(m.mean("ntrex", var, "ukr", "ukr", s, C, rot0=True) / en)))
        b3[m.name] = e
    if not b3:
        return
    inside = lambda e, k: 0.8 <= e[k]["point"] <= 1.25
    res = dict(models=b3)
    for var in "ab":
        ok = [inside(e, f"after_{var}") for e in b3.values()]
        nt = [inside(e, f"after_{var}") for e in b3.values() if not inside(e, f"before_{var}")]
        sh = float(np.mean(ok))
        v = "підтверджено" if sh >= 2 / 3 else "спростовано" if sh < 1 / 3 else "невизначено"
        if len(nt) < 3:
            v += f" (перенос майже не перевірено: поправка потрібна лише {len(nt)} моделям)"
        al = {k: abs(np.log(np.array([e[f"{k}_{var}"]["point"] for e in b3.values()]))).mean() for k in ("before", "after")}
        res[var] = dict(share_inside=sh, inside=int(sum(ok)), of=len(ok), inside_before=int(sum(inside(e, f"before_{var}") for e in b3.values())), nontrivial_inside=int(sum(nt)), nontrivial_of=len(nt),
                        mean_abs_ln_before=float(al["before"]), mean_abs_ln_after=float(al["after"]), verdict=v)
    res["verdict"] = both(res["a"]["verdict"], res["b"]["verdict"])
    V["B3"] = res


def rule_b4(V, models, corpus, C, D):
    by = {m.name: m for m in models if m.ok}
    base = "gemma-2-9b-it"
    for tag, tuned, main in (("B4_mamaylm", "mamaylm-9b", "ukr"), ("B4_bggpt", "bggpt-9b", "bul")):
        if not all(n in by and by[n].has(corpus, s) for n in (tuned, base) for s in ("eng", main, "pol")):
            continue
        res = {}
        for var in "ab":
            d = {s: D[corpus, tuned, s, var, 16] - D[corpus, base, s, var, 16] for s in (main, "pol")}
            lk = {s: ci(np.log(by[tuned].mean(corpus, "a", s, main if s == "eng" else s, "u16", C) / by[base].mean(corpus, "a", s, main if s == "eng" else s, "u16", C))) for s in (main, "eng", "pol")}
            a, p, dd = ci(d[main]), ci(d["pol"]), ci(d[main] - d["pol"])
            z = p["lo"] <= 0 <= p["hi"]
            v = "підтверджено" if a["hi"] < 0 and z else "спростовано" if a["lo"] > 0 or (not z and p["point"] * a["point"] > 0 and (a["hi"] < 0 or a["lo"] > 0)) else "невизначено"
            if v == "підтверджено" and not (dd["hi"] < 0 and lk[main]["hi"] < 0):
                v += " за буквою правила; специфічність або поліпшення самої мови не показано"
            res[var] = dict(D_main=a, D_pol=p, D_main_minus_pol=dd, ln_kl_ratio=lk, verdict=v)
        res["verdict"] = both(res["a"]["verdict"], res["b"]["verdict"])
        V[f"{tag}_{corpus}"] = res


def metric_48(V, ms, CC, D):
    """B-A2 item 7: is the UK/EN ratio of KL the same on the two FLORES sets, and what does Delta NLL say."""
    if not ms:
        return
    res = dict(models={})
    for m in ms:
        e = {}
        for full in ("u16", "q4_0"):
            x = {}
            for corpus in ("flores", "flores48"):
                s, C = scheme_name(m, corpus, full), CC[corpus]
                lk = np.log(m.mean(corpus, "a", "ukr", "ukr", s, C) / m.mean(corpus, "a", "eng", "ukr", s, C))
                rel = {g: 100 * (m.mean(corpus, "a", g, "ukr", s, C, "nq", "nfp", rot0=True) - 1) for g in ("eng", "ukr")}
                x[corpus] = (lk, rel["ukr"] - rel["eng"])
                e[f"{full}_{corpus}"] = dict(kl_ratio=expci(ci(lk)), rel_eng=ci(rel["eng"]), rel_ukr=ci(rel["ukr"]), rel_gap_pp=ci(rel["ukr"] - rel["eng"]))
            dk, dn = ci(x["flores"][0] - x["flores48"][0]), ci(x["flores"][1] - x["flores48"][1])
            e[f"{full}_ln_kl_ratio_32_minus_48"], e[f"{full}_rel_gap_32_minus_48_pp"] = dk, dn
            e[f"{full}_agree"] = bool(dk["lo"] <= 0 <= dk["hi"] and abs(dk["point"]) <= np.log(1.25))
        for c in ("flores", "flores48"):
            e[f"delta16_{c}"] = ci(D[c, m.name, "ukr", "a", 16])
        res["models"][m.name] = e
    n = len(ms)
    ok = {f: sum(e[f"{f}_agree"] for e in res["models"].values()) for f in ("u16", "q4_0")}
    res["verdict"] = "; ".join(f"{f}: KL {'узгоджена' if ok[f] >= 2 * n / 3 else 'не узгоджена'} ({ok[f]} з {n} моделей)" for f in ok)
    V["metric_32_vs_48"] = res


# ---------------------------------------------------------------- synthetic data
def synth(root, deltas, rng, cache_noise=0.0, entropy_only=False):
    """Token KL = c_model * a(token) * 2^(2 d) * (L - 1)^-2 with log-normal a; EN and UK windows of different length. Returns the true delta at L=16.
    entropy_only: the UK excess sits only in the entropy mixture (KL proportional to entropy), none within a bin."""
    from bits_measure import LEVELS
    fams = {}
    for name, (fam, d) in deltas.items():
        p = root / f"{name}.legacy32"
        p.mkdir(parents=True)
        c = np.exp(rng.normal(0, 0.5))
        names = np.array(["fp", *[f"u{x}" for x in LEVELS], "noq", "kivi2", "kivi4", "ggml:q4_0:q4_0:hada"])
        lv = np.array([np.inf, *LEVELS, 1e7, 4, 16, 14], float)
        runs = {}
        for lang, n, dd in (("eng", 180, 0.0), ("ukr", 300, d)):
            for corpus in ("flores", "ntrex"):
                T = np.maximum(60, rng.normal(n, 20, NW).astype(int))
                win, pos = np.repeat(np.arange(NW), T), np.concatenate([np.arange(t) for t in T])
                ent = rng.gamma(2.0, 1.0, len(win))
                a = np.exp(rng.normal(0, 1.0, len(win)))
                if entropy_only:
                    if lang == "ukr":
                        ent *= 4 ** dd
                    a, k2 = a * ent, 1.0
                else:
                    k2 = 4 ** dd
                kl = c * a * k2 * np.exp(rng.normal(0, 0.1, (len(lv), len(win)))) / (lv[:, None] - 1) ** 2
                dh = kl * (1 if not cache_noise else 1)
                np.savez(p / f"{corpus}_{lang}.npz", schemes=names, window=win, pos=pos, kl=kl, dh_rel=dh, ek=0 * kl + 1, ev=0 * kl + 1, var=kl, top1=(kl > np.quantile(kl[7], .9)).astype(np.int8), ent=ent, gap=ent, p2=ent * 0 + .5, lp=-1 - kl, lp_fp=ent * 0 - 1, target=win)
                runs[f"{corpus}_{lang}"] = dict(eager_max_abs_dlp=0, eager_mean_kl=0)
        true = np.log2(15 * 2 ** d + 1) - 4
        L = round(16 * 2 ** true)
        (p / "meta.json").write_text(json.dumps(dict(model=name, family=fam, pool=1, runs=runs)))
        (p / "lstar.json").write_text(json.dumps(dict(ukr=dict(delta=true, L=min((8, 16, 23, 32), key=lambda x: abs(x - L))))))
        fams[name] = true
    return fams


def synth_rotations(raw, factors=(1.3, 0.8, 0.9)):
    """Every rotation has its own wrong UK level (factors with mean 1): only the average over rotations restores the true delta."""
    for p in sorted(raw.iterdir()):
        for r, f in reversed(list(enumerate(factors))):          # rotation 0 last: it is the source of the copies
            q = p if r == 0 else p.with_name(f"{p.name}.rot{r}")
            q.mkdir(exist_ok=True)
            for c in ("flores", "ntrex"):
                for lang in ("eng", "ukr"):
                    z = dict(np.load(p / f"{c}_{lang}.npz"))
                    keep = [i for i, x in enumerate(z["schemes"]) if r == 0 or x in ("fp", "u8", "u11", "u16", "u23", "u32", "noq")]
                    for k in ("kl", "dh_rel", "ek", "ev", "var", "top1", "lp"):
                        z[k] = z[k][keep] * (f if k == "kl" and lang == "ukr" else 1)
                    z["schemes"] = z["schemes"][keep]
                    np.savez(q / f"{c}_{lang}.npz", **z)
            (q / "meta.json").write_text((p / "meta.json").read_text())


def selftest():
    rng = np.random.default_rng(7)
    words = dict(flores=dict(eng=[150] * NW, ukr=[130] * NW))
    F = ["A", "B", "C", "D", "E", "F"]
    cases = {"delta 0.40": (dict((f"m{i}", (F[i % 6], 0.40 + 0.1 * (-1) ** i)) for i in range(9)), {}), "delta 0": (dict((f"m{i}", (F[i % 6], 0.0)) for i in range(9)), {}),
             "delta 0.40, three rotations": (dict((f"m{i}", (F[i % 6], 0.40)) for i in range(9)), {}),
             "delta 0.40 through entropy only": (dict((f"m{i}", (F[i % 6], 0.40)) for i in range(9)), dict(entropy_only=True))}
    worst = 0.0
    for tag, (deltas, kw) in cases.items():
        with tempfile.TemporaryDirectory() as t:
            t = pathlib.Path(t)
            true = synth(t / "raw", deltas, rng, **kw)
            if "rotations" in tag:
                synth_rotations(t / "raw")
            for p in sorted((t / "raw").iterdir()):
                reduce_model(p, t / "data" / p.name)
            ms = [Model(p) for p in sorted((t / "data").iterdir()) if ".rot" not in p.name]
            assert all(m.n_rot == (3 if "rotations" in tag else 1) for m in ms)
            print("==", tag)
            V = analyze(ms, t, words)
            got = {r["model"]: float(r["delta"]) for r in csv.DictReader(open(t / "delta.csv")) if (r["corpus"], r["variant"], r["target_L"]) == ("flores", "a", "16")}
            err = np.array([got[k] - true[k] for k in true])
            b = V["B1"]["ntrex" if "ntrex" in V["B1"] else "flores"]["a"]
            print("   true mean %.3f, pool %.3f [%.3f, %.3f]; per model mean error %+.4f, sd %.4f" % (np.mean(list(true.values())), b["point"], b["lo"], b["hi"], err.mean(), err.std()),
                  "| residual share", {k: round(x, 2) for k, x in V["B5"]["flores"]["a"]["residual_share"].items()})
            worst = max(worst, abs(b["point"] - np.mean([np.mean([true[k] for k in true if deltas[k][0] == f]) for f in F])))
            if tag.startswith("delta 0.40") and "entropy" not in tag:
                assert "підтверджено" in b["verdict"] and V["B5"]["flores"]["a"]["bins"] == "лишається"
            elif tag == "delta 0":
                assert "спростовано" in b["verdict"]
            else:
                assert V["B5"]["flores"]["a"]["bins"] == "зникає", V["B5"]["flores"]["a"]
    # interpolation bias alone (noise-free curves)
    from bits_measure import LEVELS
    lv = list(LEVELS)
    k = 1 / (np.array(lv, float) - 1) ** 2
    bias = [delta(lv, k, k * 4 ** d, 16)[0] - (np.log2(15 * 2 ** d + 1) - 4) for d in (0.1, 0.25, 0.5, 0.75)]
    print("interpolation bias of delta at 0.1/0.25/0.5/0.75:", np.round(bias, 4), "| largest pool error", round(worst, 4))
    assert max(map(abs, bias)) < 0.03 and worst < 0.03


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("reduce", "verdict", "selftest"))
    ap.add_argument("--raw")
    a = ap.parse_args()
    if a.cmd == "selftest":
        return selftest()
    if a.cmd == "reduce":
        for p in sorted(pathlib.Path(a.raw).glob("*/meta.json")):
            from bits_measure import MODELS
            second = list(MODELS).index(json.loads(p.read_text())["model"]) >= list(MODELS).index("granite-3.3-2b") and "check" not in p.parent.name
            reduce_model(p.parent, (RES.parent / "2026-12-22_support" if second else RES) / "data" / p.parent.name)
            print("reduced", p.parent.name)
        return
    words = json.loads((RES / "ids_meta.json").read_text())["words"]
    ms = [Model(p.parent) for p in sorted((RES / "data").glob("*/windows.csv")) if ".rot" not in p.parent.name and not (p.parent.name.startswith("olmo") and "legacy" in p.parent.name)]
    analyze(ms, RES, words)


if __name__ == "__main__":
    main()
