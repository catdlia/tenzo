#!/usr/bin/env python3
"""Independent recount of D1-D3 of the support study, written from its PLAN.md (80c7ad7, amendments D-A1 and D-A2 at 91d3e62) BEFORE any new delta.
Input: data/*/windows.csv of the bits branch (rotation 0). The branch's analyzer was not opened.
Usage: recount_support.py [--ref REF] [--out FILE]"""
import argparse, collections, csv, io, json, pathlib, sys
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from recount_bits import git, crossing, ROOT
DIRS = ["results/2026-12-22_support/data", "results/2026-12-22_bits/data"]  # the first one wins
LANGS = dict(DE="deu", CS="ces", PL="pol", BG="bul", UK="ukr", TR="tur", EL="ell"); K = list(LANGS); N = 10000; CORP, MEASURE = "ntrex", "kl"
COLAB = ("origin/claude/2026-12-19-colab", "results/2026-12-22_bits_colab/bits")  # raw per-language files, one per corpus and language
norm = lambda r: r.split("/")[-1].lower().replace("meta-", "")


def colab():
    """(repo, family, corpus, lang, rows) for every model in the Colab branch, rotation 0"""
    ref, d0 = COLAB
    for f in git("ls-tree", "-r", "--name-only", ref, d0).split():
        d, n = f.rsplit("/", 1)
        if not n.endswith(".csv") or n.count("_") != 1 or ".rot" in d: continue
        meta = json.loads(git("show", f"{ref}:{d}/meta.json")); yield meta["repo"], meta["family"], *n[:-4].split("_"), list(csv.DictReader(io.StringIO(git("show", f"{ref}:{f}"))))


def load(ref):
    out = {}
    for repo, fam, c, l, rows in colab():
        T = {}
        for r in rows:
            if r["scheme"][0] == "u": T.setdefault(int(r["scheme"][1:]), {})[int(r["window"])] = (float(r["n"]), float(r["kl_sum" if MEASURE == "kl" else "top1_changes"]))
        for L, v in T.items():
            if len(v) == 32: out.setdefault(norm(repo), dict(family=fam, repo=repo, T={}))["T"][c, l, L] = np.array([v[w] for w in range(32)])
    for D in DIRS:
        names = git("ls-tree", "-r", "--name-only", ref, D).split()
        for d in sorted({n.rsplit("/", 1)[0] for n in names if n.endswith("/windows.csv")}):
            key = d.split("/")[-1]
            if ".rot1" in key or ".rot2" in key: continue
            meta = json.loads(git("show", f"{ref}:{d}/meta.json")); T = collections.defaultdict(dict)
            for r in csv.DictReader(io.StringIO(git("show", f"{ref}:{d}/windows.csv"))):
                if r["variant"] == "a" and r["scheme"][0] == "u": T[r["corpus"], r["lang"], int(r["scheme"][1:])][int(r["window"])] = (float(r["n"]), float(r["kl" if MEASURE == "kl" else "top1"]))
            m = out.setdefault(norm(meta["repo"]), dict(family=meta["family"], repo=meta["repo"], T={}))
            for k, v in T.items():
                if len(v) == 32: m["T"].setdefault(k, np.array([v[w] for w in range(32)]))
    return {m: v for m, v in out.items() if v["T"]}


def lkl(m, c, l, L, W): t = m["T"][c, l, L]; return np.log((W @ t[:, 1]) / (W @ t[:, 0]))


def bits(m, c, l, W, tgt=16):
    """log2 of the levels at which language l has the per-token KL of English at `tgt`, minus log2(tgt); clipped to [-1, 2]"""
    grid = (3, 4, 5, 6, 8, 11, 16, 23, 32, 64) if c == "flores" else (8, 11, 16, 23, 32, 64)  # plan B: L* is not on the NTREX curve
    g = lambda x: sorted(L for (cc, ll, L) in m["T"] if cc == c and ll == x and L in grid)
    if tgt not in g("eng") or len(g(l)) < 3: return None
    y = np.stack([lkl(m, c, l, L, W) for L in g(l)], 1); b, _ = crossing(np.log2(g(l)), y, lkl(m, c, "eng", tgt, W)); d = b - np.log2(tgt)
    flat = np.isnan(d); d[flat] = np.where(y[flat, -1] > lkl(m, c, "eng", tgt, W)[flat], 2, -1); return np.clip(d, -1, 2)


def coef(D, Z, w):
    """declared in delta ~ model + language + declared; w: model weights; missing cells are nan"""
    n, k = D.shape; i, j = np.nonzero(~np.isnan(D)); M = np.zeros((len(i), n + k)); r = np.arange(len(i)); M[r, i] = 1; M[r, n + j] = 1
    s = np.sqrt(w[i]); q = lambda v: v * s - (M * s[:, None]) @ np.linalg.lstsq(M * s[:, None], v * s, rcond=None)[0]
    z, y = q(Z[i, j].astype(float)), q(D[i, j]); d = z @ z; return z @ y / d if d > 1e-9 else np.nan


ci = lambda v: [float(x) for x in np.nanpercentile(v, [2.5, 97.5])]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--ref", default="origin/claude/2026-12-22-bits"); ap.add_argument("--out", default="results/paper/recount_support.json"); ap.add_argument("--corpus", default="ntrex"); ap.add_argument("--measure", default="kl", choices=["kl", "top1"]); a = ap.parse_args()
    global CORP, MEASURE; CORP, MEASURE = a.corpus, a.measure
    ref = git("rev-parse", a.ref).strip(); M = load(ref); rng = np.random.default_rng(0); one = np.ones((1, 32))
    W = np.stack([np.bincount(r, minlength=32) for r in rng.integers(0, 32, (N, 32))]).astype(float)
    sup = {norm(r["hf_repo"]): r for r in csv.DictReader(open(ROOT / "results/paper/LANG_SUPPORT.csv"))}
    res = dict(ref=ref, delta={}); P, B = {}, {}
    for m in M:
        for c in ("ntrex", "flores", "wmt24pp"):
            for l in K:
                p = bits(M[m], c, LANGS[l], one)
                if p is not None: P[m, c, l] = p[0]; B[m, c, l] = bits(M[m], c, LANGS[l], W); res["delta"][f"{m}|{c}|{l}"] = [float(p[0]), *ci(B[m, c, l])]
    # D1
    Z = {m: [int(sup[m][l]) for l in K] for m in M if m in sup and all(sup[m][l] in "01" for l in K)}
    full = [m for m in Z if all((m, CORP, l) in P for l in K)]; use = [m for m in full if 0 < sum(Z[m]) < 7]
    def d1(ms, langs=range(7)):
        langs = list(langs); ms = [m for m in ms if 0 < sum(Z[m][j] for j in langs) < len(langs)]
        if len(ms) < 2: return dict(n_models=len(ms))
        z = np.array([[Z[m][j] for j in langs] for m in ms]); D = np.array([[P[m, CORP, K[j]] for j in langs] for m in ms]); fam = [M[m]["family"] for m in ms]; F = sorted(set(fam)); G = np.array([[f == g for f in fam] for g in F], float); G /= G.sum(1, keepdims=True)
        st = lambda D, z: (D * (1 - z)).sum(-1) / (1 - z).sum(-1) - (D * z).sum(-1) / z.sum(-1)
        s = st(D, z); t = (G @ s).mean(); Db = np.stack([np.stack([B[m, CORP, K[j]] for j in langs], 1) for m in ms]); sb = np.stack([st(Db[i], z[i]) for i in range(len(ms))])
        fb = G @ sb; pick = rng.integers(0, len(F), (len(F), N)); lo, hi = ci(np.take_along_axis(fb, pick, 0).mean(0))
        R = 100000; nul = np.zeros((len(ms), R))
        for i in range(len(ms)): zz = z[i][np.argsort(rng.random((R, len(langs))), 1)]; nul[i] = st(D[i], zz)
        p = (1 + int(((G @ nul).mean(0) >= t - 1e-12).sum())) / (1 + R); enough = len(ms) >= 6 and len(F) >= 4
        v = "refuted" if hi < .05 else "confirmed" if lo > 0 and p < .01 else "inconclusive"
        return dict(n_models=len(ms), families=F, diff=float(t), lo=lo, hi=hi, p=p, per_model=dict(zip(ms, map(float, s))), verdict=v if enough else "interim: " + v)
    def adj(ms):
        if len(ms) < 3: return None
        z = np.array([Z[m] for m in ms]); D = np.array([[P[m, CORP, l] for l in K] for m in ms]); fam = np.array([M[m]["family"] for m in ms]); F = sorted(set(fam)); r = np.random.default_rng(1); v = []
        for b in range(2000):
            cnt = np.bincount(r.integers(0, len(F), len(F)), minlength=len(F)); w = np.array([cnt[F.index(f)] for f in fam], float); k = w > 0
            v.append(coef(np.array([[B[m, CORP, l][b] for l in K] for m in np.array(ms)[k]]), z[k], w[k]))
        return dict(models=ms, coef=float(coef(D, z, np.ones(len(ms)))), ci=ci(v), undefined=float(np.isnan(v).mean()))
    seen = {"smollm3-3b-base", "smollm3-3b", "llama-3.2-3b"}
    res["D1"] = dict(main=d1(use), without_seen=d1([m for m in use if m not in seen]), without_DE_UK=d1(use, [1, 2, 3, 5, 6]), adjusted_D1_models=adj(use), adjusted_with_all_or_none=adj(full))
    # D2
    rows = {}; also = {}
    for r in csv.DictReader(io.StringIO(git("show", f"{ref}:results/2026-12-22_support/pairs.csv"))): also[r["adapted"]] = set(r["other_languages_also_taught"].split())
    taught = lambda repo: {"CS", "BG", "UK"} if "pllum" in repo.lower() else set()  # the only non-empty row of pairs.csv
    assert {k: v for k, v in also.items() if v} == {"pllum-8b": {"CS", "BG", "UK"}}, also
    for r in csv.DictReader(open(ROOT / "results/paper/ADAPT_PAIRS.csv")):
        b = next((x for x in (norm(r["base_repo"]), norm(r["base_open_mirror"] or "-")) if x in M), None); q = norm(r["adapted_repo"]); l = r["lang"]
        if r["tier"] != "main" or not b or q not in M: continue
        o = [k for k in K if k != l and k not in taught(r["adapted_repo"]) and (b, CORP, k) in P and (q, CORP, k) in P]
        if not o or (b, CORP, l) not in P or (q, CORP, l) not in P: continue
        ch = lambda k, S: S[b, CORP, k] - S[q, CORP, k]; f = lambda S: (ch(l, S), sum(ch(k, S) for k in o) / len(o)); (x, y), (xb, yb) = f(P), f(B)
        KL = {f"{w}_{k}": float(np.exp(lkl(M[mm], CORP, LANGS.get(k, "eng"), 16, one)[0])) for w, mm in (("base", b), ("adapted", q)) for k in ("EN", l)}
        near = min(o, key=lambda k: abs(P[b, CORP, k] - P[b, CORP, l])); far = [k for k in o if k in ("DE", "TR", "EL")]
        rows[r["adapted_repo"]] = dict(near=near, vs_nearest=float(x - ch(near, P)), vs_DE_TR_EL=float(x - np.mean([ch(k, P) for k in far])) if far else None, lang=l, base=b, base_family=M[b]["family"], delta_base=float(P[b, CORP, l]), delta_adapted=float(P[q, CORP, l]), drop=float(x), drop_ci=ci(xb), others=float(y), did=float(x - y), did_ci=ci(xb - yb), floor=bool(P[b, CORP, l] < .1), KL16=KL, n_others=len(o), _b=(xb, yb, ch(near, B)))
    if rows:
        R_ = list(rows.values()); fam = np.array([r["base_family"] for r in R_]); F = sorted(set(fam)); X = np.stack([r["_b"][0] for r in R_]); Y = X - np.stack([r["_b"][1] for r in R_])
        C = np.stack([np.bincount(z, minlength=len(F)) for z in rng.integers(0, len(F), (N, len(F)))]).astype(float); w = C[:, [F.index(f) for f in fam]].T; s = w.sum(0); s[s == 0] = np.nan
        ok = len(R_) >= 5 and len({r["lang"] for r in R_}) >= 3; did = np.mean([r["did"] for r in R_]); dr = np.mean([r["drop"] for r in R_]); a1, a2 = ci((w * Y).sum(0) / s), ci((w * X).sum(0) / s); Q = X - np.stack([r["_b"][2] for r in R_]); u = np.stack([np.bincount(z, minlength=len(R_)) for z in rng.integers(0, len(R_), (N, len(R_)))]).astype(float).T
        pb = lambda V: ci((u * V).sum(0) / len(R_)); a1p, a2p, a3p = pb(Y), pb(X), pb(Q); pos = float(np.mean([r["did"] > 0 for r in R_]))
        for r in R_: r.pop("_b")
        res["D2"] = dict(pairs=rows, base_families=F, did=float(did), did_ci_pairs=a1p, did_ci_families=a1, drop=float(dr), drop_ci_pairs=a2p, drop_ci_families=a2, vs_nearest=float(np.mean([r["vs_nearest"] for r in R_])), vs_nearest_ci_pairs=a3p, share_positive=pos, verdict=("" if ok else "interim: ") + ("refuted" if a1p[1] < 0 else "confirmed" if a1p[0] > 0 and pos >= .75 and a2p[0] > 0 else "inconclusive"), specific_to_language=a3p[0] > 0)
    # D3
    pr = [(m, l) for m in M for l in K if (m, "ntrex", l) in P and (m, "flores", l) in P and "qwen2.5" not in m]; old = {(m, l) for m, l in pr if l in ("UK", "DE") and M[m]["family"] in ("SmolLM3", "Llama-3", "Gemma-3", "EuroLLM", "Qwen3") and m not in ("llama-3.2-1b", "llama-3.1-8b")}; res["D3"] = {}
    for name, S in (("new", [x for x in pr if x not in old]), ("seen", [x for x in pr if x in old]), ("all", pr)):
        ms = sorted({m for m, _ in S}); x = np.array([P[m, "ntrex", l] for m, l in S]); y = np.array([P[m, "flores", l] for m, l in S])
        if len(S) < 4 or len(ms) < 3: res["D3"][name] = dict(n=len(S)); continue
        ix = {m: [i for i, s in enumerate(S) if s[0] == m] for m in ms}; bx, by = (np.stack([B[m, c, l] for m, l in S]) for c in ("ntrex", "flores")); perm = rng.permutation(N); v = []
        for b in range(N): i = np.concatenate([ix[ms[j]] for j in rng.integers(0, len(ms), len(ms))]); v.append(np.corrcoef(bx[i, b], by[i, perm[b]])[0, 1])
        dm = lambda z: np.concatenate([z[ix[m]] - z[ix[m]].mean() for m in ms]); med = float(np.median(abs(x - y))); lo, hi = ci(v)
        res["D3"][name] = dict(n=len(S), models=len(ms), r=float(np.corrcoef(x, y)[0, 1]), lo=lo, hi=hi, r_within_model=float(np.corrcoef(dm(x), dm(y))[0, 1]), median_abs_diff=med, holds=bool(lo > .8 and med < .1))
    v = [P[k] > 0 for k in P if k[1] == CORP]; res["D5"] = dict(share_positive=float(np.mean(v)), n=len(v))
    (ROOT / a.out).write_text(json.dumps(res, indent=1, default=str) + "\n"); print(ref[:7], sorted(M))
    print("delta", CORP, MEASURE); [print("  %-28s" % m, " ".join(f"{l} {P[m, CORP, l]:+.2f}" if (m, CORP, l) in P else f"{l}   -  " for l in K), "| card", "".join(map(str, Z[m])) if m in Z else "?") for m in M]
    for k in ("D1", "D2", "D3", "D5"): print(k, json.dumps(res.get(k), indent=1, default=str))


if __name__ == "__main__":
    main()
