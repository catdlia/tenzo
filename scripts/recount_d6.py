#!/usr/bin/env python3
"""Independent recount of rule D6 (PLAN.md section 8, b5b844a), written BEFORE any delta of an unseen family. The branch's function d6 was not opened.
delta(L=16, all positions) ~ model constant + ln(NLL/char vs EN) + ln(tokens/char vs EN), bootstrap over families; the same with language constants.
Usage: recount_d6.py [--ref REF] [--out FILE]; --selftest checks the regression on made-up numbers."""
import argparse, csv, io, json, pathlib, sys
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import recount_support as S
from recount_bits import git, ROOT
SEEN = {"SmolLM3", "Llama-3", "Gemma-3", "Qwen3", "OLMo-2", "EuroLLM", "Qwen2.5"}; NB = 2000
ONE = np.ones((1, 32))


def slope(D, X, T, w, lang):
    """weighted least squares coefficient of X; model constants, T, and language constants if lang; nan if not identified"""
    n, k = D.shape; M = np.zeros((n * k, n + 1 + k * lang)); r = np.arange(n * k); i, j = r // k, r % k
    M[r, i] = 1; M[:, n] = T.ravel()
    if lang: M[r, n + 1 + j] = 1
    s = np.sqrt(w[i])[:, None]; M = M * s; y = D.ravel() * s[:, 0]; x = X.ravel() * s[:, 0]
    x = x - M @ np.linalg.lstsq(M, x, rcond=None)[0]; d = x @ x; return float(x @ y / d) if d > 1e-6 * max(1e-12, (X.ravel() ** 2 * w[i]).sum()) else np.nan


def fit(D, X, T, fam):
    fam = np.array(fam); F = sorted(set(fam)); rng = np.random.default_rng(0); one = np.ones(len(fam)); out = dict(models=len(fam), families=F)
    for name, lang in (("plain", 0), ("language_constants", 1)):
        v = []
        for _ in range(NB):
            c = np.bincount(rng.integers(0, len(F), len(F)), minlength=len(F)); w = np.array([c[F.index(f)] for f in fam], float); k = w > 0; v.append(slope(D[k], X[k], T[k], w[k], lang))
        lo, hi = (float(q) for q in np.nanpercentile(v, [2.5, 97.5])); loo = {f: slope(D[fam != f], X[fam != f], T[fam != f], one[fam != f], lang) for f in F} if len(F) > 1 else {}
        out[name] = dict(coef=slope(D, X, T, one, lang), lo=lo, hi=hi, undefined=float(np.isnan(v).mean()), without_family=loo)
    p, q = out["plain"], out["language_constants"]
    v = "refuted" if p["hi"] * np.log(2) < .05 else "confirmed" if p["lo"] > 0 and all(x > 0 for x in p["without_family"].values()) else "inconclusive"
    out["verdict"] = ("" if len(F) >= 4 else "interim: ") + v; out["may_say_knows_worse"] = v == "confirmed" and q["lo"] > 0
    out["per_model"] = [slope(D[[i]], X[[i]], T[[i]], one[:1], 0) for i in range(len(fam))]; return out


def nll(ref):
    """(model, corpus, lang) -> (sum of base NLL, tokens)"""
    out = {}
    for repo, _, c, l, rows in S.colab():
        v = [(-float(r["lp_fp_sum"]), float(r["n"])) for r in rows if r["scheme"] == "fp"]
        if len(v) == 32: out[S.norm(repo), c, l] = np.sum(v, 0)
    for d in S.DIRS:
        names = git("ls-tree", "-r", "--name-only", ref, d).split()
        for f in names:
            if not f.endswith("/windows.csv") or ".rot1" in f or ".rot2" in f: continue
            m = S.norm(json.loads(git("show", f"{ref}:{f[:-11]}meta.json"))["repo"]); t = {}
            for r in csv.DictReader(io.StringIO(git("show", f"{ref}:{f}"))):
                if r["variant"] == "a" and r["scheme"] == "fp": t.setdefault((r["corpus"], r["lang"]), {})[int(r["window"])] = (float(r["nfp"]), float(r["n"]))
            for k, v in t.items():
                if len(v) == 32: out.setdefault((m, *k), np.sum(list(v.values()), 0))
    return out


def noise(ref):
    """delta_noise = 0.5 log2((1 - p2_X) / (1 - p2_EN)); added after the first numbers were seen, formula from the plan"""
    out = {}
    for repo, _, c, l, rows in S.colab():
        v = [(float(r["p2_sum"]), float(r["n"])) for r in rows if r["scheme"] == "fp"]
        if len(v) == 32: q = np.sum(v, 0); out[S.norm(repo), c, l] = q[0] / q[1]
    for d in S.DIRS:
        for f in git("ls-tree", "-r", "--name-only", ref, d).split():
            if not f.endswith("/tokens_summary.csv") or ".rot1" in f or ".rot2" in f: continue
            m = S.norm(json.loads(git("show", f"{ref}:{f[:-18]}meta.json"))["repo"])
            for r in csv.DictReader(io.StringIO(git("show", f"{ref}:{f}"))):
                if r["scheme"] == "u16" and r.get("p2_mean"): out.setdefault((m, r["corpus"], r["lang"]), float(r["p2_mean"]))
    return out


def main():
    a = argparse.ArgumentParser(); a.add_argument("--ref", default="origin/claude/2026-12-22-bits"); a.add_argument("--out", default="results/paper/recount_d6.json"); a.add_argument("--selftest", action="store_true"); a.add_argument("--measure", default="kl", choices=["kl", "top1"]); a = a.parse_args(); S.MEASURE = a.measure
    if a.selftest: return selftest()
    ref = git("rev-parse", a.ref).strip(); M = S.load(ref); B = nll(ref); P2 = noise(ref); ch = json.loads(git("show", f"{ref}:results/2026-12-22_support/ids_meta.json"))["chars"]; ch = {**ch, **json.loads(git("show", f"{ref}:results/2026-12-22_support/wmt24pp/ids_meta.json"))["chars"]}
    adapted = {S.norm(r["adapted_repo"]) for r in csv.DictReader(open(ROOT / "results/paper/ADAPT_PAIRS.csv"))}; res = dict(ref=ref)
    for c in ("ntrex", "flores", "wmt24pp"):
        C = {l: float(np.sum(v)) for l, v in ch[c].items()}
        def table(ms):
            z = [[(S.bits(M[m], c, g, ONE)[0], np.log(B[m, c, g][0] / C[g] / (B[m, c, "eng"][0] / C["eng"])), np.log(B[m, c, g][1] / C[g] / (B[m, c, "eng"][1] / C["eng"]))) for g in S.LANGS.values()] for m in ms]; return np.array(z).transpose(2, 0, 1)
        full = [m for m in M if m not in adapted and M[m]["family"] != "Qwen2.5" and all(S.bits(M[m], c, g, ONE) is not None for g in S.LANGS.values())]
        for name, ms in (("verdict_models", [m for m in full if M[m]["family"] not in SEEN]), ("seen_models_exploratory", [m for m in full if M[m]["family"] in SEEN])):
            fam = [M[m]["family"] for m in ms]
            if len(set(fam)) < 2: res[f"{c}_{name}"] = dict(models=ms); continue
            D, X, T = table(ms); r = fit(D, X, T, fam); r["models"] = ms; res[f"{c}_{name}"] = r
            if all((m, c, g) in P2 for m in ms for g in ("eng", *S.LANGS.values())):
                Z = np.array([[.5 * np.log2((1 - P2[m, c, g]) / (1 - P2[m, c, "eng"])) for g in S.LANGS.values()] for m in ms]); q = fit(D - Z, X, T, fam); r["noise_removed"] = {k: q[k] for k in ("plain", "language_constants")}
            r["span"] = {m: float(D[i, X[i].argmax()] - D[i, X[i].argmin()]) for i, m in enumerate(ms)}; r["span_median"] = float(np.median(list(r["span"].values())))  # least known minus best known language
            if "seen" in name: r["verdict"] = "none, exploratory"; r.pop("may_say_knows_worse")
    (ROOT / a.out).write_text(json.dumps(res, indent=1) + "\n"); print(json.dumps(res, indent=1))


def selftest():
    global NB; NB = 300; rng = np.random.default_rng(1); fam = list("ABCDEF")
    for name, b, g in (("effect 0.6", .6, 0), ("no effect", 0, 0), ("language only", 0, 1)):
        c = []; v = []; s = []
        for _ in range(40):
            hard = np.array([.05, .3, .3, .35, .35, .4, .3]); X = hard + rng.normal(0, .15, (6, 7)); T = rng.normal(.5, .25, (6, 7)); D = b * X + g * .8 * hard + rng.normal(0, .3, (6, 1)) + rng.normal(0, .05, X.shape)
            r = fit(D, X, T, fam); c.append(r["plain"]["coef"]); v.append(r["verdict"] == "confirmed"); s.append(r["may_say_knows_worse"])
        print(f"{name:14s} mean coefficient {np.mean(c):+.2f}; confirmed {np.mean(v):.0%}; may say 'knows worse' {np.mean(s):.0%}")


if __name__ == "__main__":
    main()
