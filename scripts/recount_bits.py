#!/usr/bin/env python3
"""Independent recount of B1-B3 of the bits study, written from PLAN.md (with B-A1, B-A2) only.
Input: per-window sums data/*/windows.csv of the bits branch, read with `git show`. The branch's analyzer was not opened.
Usage: recount_bits.py [--ref REF] [--out FILE]"""
import argparse, collections, csv, io, json, pathlib, subprocess as sp
import numpy as np
from scipy.stats import t as tdist
ROOT = pathlib.Path(__file__).resolve().parents[1]
D = "results/2026-12-22_bits/data"
GRID = {"flores": [3, 4, 5, 6, 8, 11, 16, 23, 32, 64, 256], "ntrex": [8, 11, 16, 23, 32]}
N = 10000


def git(*a):
    return sp.run(["git", "-C", str(ROOT), *a], capture_output=True, text=True, check=True).stdout


def crossing(x, y, target):
    """Largest b where the curve crosses `target`; x ascending (P,), y (R,P), target (R,). -> b, extrapolated"""
    y = np.atleast_2d(y); R, P = y.shape
    b = np.full(R, np.nan); ext = np.zeros(R, bool); todo = np.ones(R, bool)
    for i in range(P - 2, -1, -1):
        lo, hi = y[:, i] - target, y[:, i + 1] - target
        hit = todo & (lo * hi <= 0) & (lo != hi)
        b[hit] = x[i] + (x[i + 1] - x[i]) * lo[hit] / (lo[hit] - hi[hit]); todo &= ~hit
    for r in np.flatnonzero(todo):
        i = P - 2 if (y[r] > target[r]).all() else 0
        s = (y[r, i + 1] - y[r, i]) / (x[i + 1] - x[i])
        v = x[i] + (target[r] - y[r, i]) / s if s else np.nan
        ext[r] = True; b[r] = v if x[0] - 1 <= v <= x[-1] + 1 else np.nan
    return b, ext


def load(ref):
    out, rots = {}, collections.defaultdict(dict)
    names = git("ls-tree", "-r", "--name-only", ref, D).split()
    for d in sorted({n.rsplit("/", 1)[0] for n in names}):
        meta = json.loads(git("show", f"{ref}:{d}/meta.json")); T = collections.defaultdict(dict)
        for r in csv.DictReader(io.StringIO(git("show", f"{ref}:{d}/windows.csv"))):
            T[r["corpus"], r["variant"], r["lang"], r["partner"], r["scheme"]][int(r["window"])] = (float(r["n"]), float(r["kl"]))
        T = {k: np.array([v[w] for w in range(len(v))]) for k, v in T.items()}
        name = d.split("/")[-1]
        if name[:-1].endswith(".rot"):
            rots[name[:-5]][name[-1]] = T; continue
        out[name] = dict(family=meta["family"], pool=meta["pool"], T=T, lstar=json.loads(git("show", f"{ref}:{d}/lstar.json")) if f"{d}/lstar.json" in names else {})
    for m in out:  # mean of the window sums over three rotations, only where all three exist
        r = rots.get(m, {}); T = out[m]["T"]; out[m]["T3"] = None
        if len(r) == 2:
            ks = [k for k in T if all(k in x for x in r.values()) and k[4][0] == "u"]
            for k in ks:
                assert all((x[k][:, 0] == T[k][:, 0]).all() for x in r.values()), k
            out[m]["T3"] = {k: np.stack([T[k][:, 0], np.mean([T[k][:, 1]] + [x[k][:, 1] for x in r.values()], 0)], 1) for k in ks}
    return out


def table(m, corpus, var, lang, tgt, mixed=False):
    """sums used for B1/B2: three-rotation means for targets 16 and 8 if they exist for this pair, otherwise rotation 0"""
    t3 = m["T3"]
    if tgt == 4 or not t3 or (corpus, var, lang, "" if var == "a" else lang, "u16") not in t3: return m["T"]
    return {**m["T"], **t3} if mixed else t3


def curves(T, corpus, var, lang, W):
    """bits, log KL per token for `lang` and its English partner; W (R,32) window multiplicities"""
    ep = "" if var == "a" else lang
    L = [l for l in GRID[corpus] if (corpus, var, lang, ep, f"u{l}") in T and (corpus, var, "eng", ep, f"u{l}") in T]
    f = lambda lg, p: np.stack([np.log((W @ T[corpus, var, lg, p, f"u{l}"][:, 1]) / (W @ T[corpus, var, lg, p, f"u{l}"][:, 0])) for l in L], 1)
    return L, np.log2(L), f(lang, ep), f("eng", ep)


def delta(T, corpus, var, lang, tgt, W):
    L, x, y, e = curves(T, corpus, var, lang, W); t = e[:, L.index(tgt)]
    b, x1 = crossing(x, y, t); be, x2 = crossing(x, e, t)
    return b - be, x1 | x2


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--ref", default="origin/claude/2026-12-22-bits"); ap.add_argument("--out", default="results/paper/recount_bits.json")
    ap.add_argument("--mixed", action="store_true", help="keep rotation-0 points outside L=8..32 on the averaged curve"); a = ap.parse_args()
    ref = git("rev-parse", a.ref).strip(); M = load(ref); rng = np.random.default_rng(0)
    W = np.stack([np.bincount(r, minlength=32) for r in rng.integers(0, 32, (N, 32))]).astype(float); one = np.ones((1, 32))
    healthy = [m for m in M if M[m]["pool"]]
    has = lambda m, c, l: all((c, v, x, "" if v == "a" else l, "u16") in M[m]["T"] for v in "ab" for x in (l, "eng"))
    res = dict(ref=ref, three_rotations=[m for m in healthy if M[m]["T3"]], models=healthy, delta={}, pool={}, b2={}, b3={}); bs = {}
    ci = lambda v: [float(q) for q in np.nanpercentile(v, [2.5, 97.5])]
    for corpus in GRID:
        for var in "ab":
            for lang in ("ukr", "deu", "pol", "ces", "bul", "tur", "ell"):
                pool = [m for m in healthy if has(m, corpus, lang)]
                if len({M[m]["family"] for m in pool}) < 3: continue
                fams = sorted({M[m]["family"] for m in pool})  # models with data for this corpus and language
                F = np.stack([np.bincount(r, minlength=len(fams)) for r in np.random.default_rng(2).integers(0, len(fams), (N, len(fams)))]).astype(float)
                for tgt in ((16, 8, 4) if corpus == "flores" else (16, 8)):
                    k = f"{corpus}.{var}.{lang}.{tgt}"; P, Bt = [], []
                    for m in pool:
                        T = table(M[m], corpus, var, lang, tgt, a.mixed); p, _ = delta(T, corpus, var, lang, tgt, one); b, ex = delta(T, corpus, var, lang, tgt, W)
                        res["delta"][f"{m}|{k}"] = [float(p[0]), *ci(b), float(ex.mean())]; P.append(p[0]); Bt.append(b)
                    P, Bt = np.array(P), np.stack(Bt); fi = np.array([fams.index(M[m]["family"]) for m in pool])
                    fm = np.array([P[fi == i].mean() for i in range(len(fams))]); fb = np.stack([Bt[fi == i].mean(0) for i in range(len(fams))], 1)
                    boot = (F * fb).sum(1) / F.sum(1); bs[k] = (fm, boot); lo, hi = ci(boot)
                    h = tdist.ppf(.975, len(fams) - 1) * fm.std(ddof=1) / len(fams) ** .5
                    share = float((P > 0).mean())
                    v = "refuted" if hi < .1 else "confirmed" if lo > 0 and share >= .75 else "inconclusive"
                    res["pool"][k] = dict(n_models=len(pool), n_families=len(fams), delta=float(fm.mean()), lo=lo, hi=hi, t_lo=float(fm.mean() - h), t_hi=float(fm.mean() + h), share_pos=share, b1=v if tgt == 16 else None,
                                          loo={f: float(np.delete(fm, i).mean()) for i, f in enumerate(fams)})
                k = f"{corpus}.{var}.{lang}"; d = bs[k + ".8"][1] - bs[k + ".16"][1]; lo, hi = ci(d)
                res["b2"][k] = dict(diff=float((bs[k + ".8"][0] - bs[k + ".16"][0]).mean()), lo=lo, hi=hi, verdict="confirmed" if lo >= -.25 and hi <= .25 else "refuted" if lo > .25 or hi < -.25 else "inconclusive")
    for lang in ("ukr", "deu"):
        for var in "ab":
            rows = {}
            for m in [m for m in healthy if has(m, "ntrex", lang) and M[m]["lstar"]]:
                T = M[m]["T"]; d = delta(T, "flores", "a", lang, 16, one)[0][0]; Ls = int(np.clip(round(16 * 2 ** d), 3, 256)); ep = "" if var == "a" else lang
                r = lambda s, l, p: T["ntrex", var, l, p, s][:, 1].sum() / T["ntrex", var, l, p, s][:, 0].sum()
                have = ("ntrex", var, lang, ep, f"u{Ls}") in T
                e = r("u16", "eng", ep); rows[m] = dict(L=Ls, L_theirs=M[m]["lstar"][lang]["L"], before=r("u16", lang, ep) / e, after=r(f"u{Ls}", lang, ep) / e if have else None)
            ok = [.8 <= x["after"] <= 1.25 for x in rows.values() if x["after"]]; need = [x for x in rows.values() if not .8 <= x["before"] <= 1.25]
            s = np.mean(ok); res["b3"][f"{lang}.{var}"] = dict(rows=rows, n_ok=int(sum(ok)), n=len(ok), n_needed=len(need), verdict="confirmed" if s >= 2 / 3 else "refuted" if s < 1 / 3 else "inconclusive")
    (ROOT / a.out).write_text(json.dumps(res, indent=1) + "\n")
    print(ref[:7], healthy)
    for k, v in res["pool"].items():
        print(f"{k:18s} {v['delta']:+.3f} [{v['lo']:+.3f},{v['hi']:+.3f}] t[{v['t_lo']:+.3f},{v['t_hi']:+.3f}] pos {v['share_pos']:.2f} {v['b1'] or ''} n={v['n_models']}")
    for k in ("ntrex.a.ukr.16", "flores.a.ukr.16"):
        print(k, {m: [round(z, 3) for z in res["delta"][f"{m}|{k}"]] for m in healthy if f"{m}|{k}" in res["delta"]}, "loo", {f: round(x, 3) for f, x in res["pool"][k]["loo"].items()})
    for k, v in res["b2"].items():
        print("B2", k, v)
    for k, v in res["b3"].items():
        print("B3", k, v["verdict"], v["n_ok"], v["n"], "needed", v["n_needed"], {m: (x["L"], x["L_theirs"], round(x["before"], 3), x["after"] and round(x["after"], 3)) for m, x in v["rows"].items()})


if __name__ == "__main__":
    main()
