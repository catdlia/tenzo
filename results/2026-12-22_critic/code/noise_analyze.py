"""C2 verdicts: how much of the D6 slope and of the level does each noise reproduce. python noise_analyze.py [DIR with <model>/ntrex_<lang>.csv] -> ../noise_verdicts.json
Noise -> bits: sigma(L) is set so that the noise KL on English equals the measured KL_EN(L); the same sigma(L) for language X; then the usual delta. Re-fitted in every draw."""
import csv, json, pathlib, sys
import numpy as np
import crit as K, variants as V
T, C = V.table(), K.draws(10000)
B4 = np.log2([8, 16, 32]); mk = lambda m, l, L: V.mean_kl(T[m]["a", l, "", f"u{L}"], C, False)


def from_ratio(m, r):                       # first order: KL_X(sigma) = r * KL_EN(sigma) at every strength
    lv = [L for L in K.GRID if ("a", "eng", "", f"u{L}") in T[m]]; y = np.stack([np.log(mk(m, "eng", L)) for L in lv], -1)
    return np.clip(K.crossing(np.log2(lv), y + np.log(r)[:, None], np.log(mk(m, "eng", 16)))[0] - 4, -1, 2)


def lin(x, xs, ys):                         # piecewise linear with continued end segments; xs [B, k] ascending
    i = np.clip((x[:, None] > xs).sum(1) - 1, 0, xs.shape[1] - 2)[:, None]; g = lambda a, j: np.take_along_axis(a, j, 1)[:, 0]
    return g(ys, i) + (x - g(xs, i)) * (g(ys, i + 1) - g(ys, i)) / (g(xs, i + 1) - g(xs, i))


def load(d):
    N = {}
    for f in pathlib.Path(d).glob("*/ntrex_*.csv"):
        R = list(csv.DictReader(open(f))); N.setdefault(R[0]["model"], {})[R[0]["lang"]] = {k: np.array([float(r[k]) for r in R]) for k in R[0] if k not in ("model", "lang")}
    return N


def noise_delta(kind, m, l, N):
    if kind == "N1":
        q = lambda x: 1 - (C @ T[m]["a", x, "", "u16"]["p2"]) / (C @ T[m]["a", x, "", "u16"]["n"]) if N is None else 1 - (C @ N[m][x]["p2"]) / (C @ N[m][x]["n"])
        return from_ratio(m, q(l) / q("eng"))
    per = lambda x, c: (C @ N[m][x][c]) / (C @ N[m][x]["n"])
    if kind in ("N2_rel", "N2_abs"):
        return from_ratio(m, per(l, kind.lower()) / per("eng", kind.lower()))
    c = {"N3": "n3", "N4": "n4"}[kind]; s = np.broadcast_to(np.log([.25, .5, 1., 2.]), (len(C), 4))
    e, x = (np.log(np.stack([per(z, f"{c}_{j}") for j in range(4)], 1)) for z in ("eng", l))
    lv = [L for L in K.GRID if ("a", "eng", "", f"u{L}") in T[m]]
    y = np.stack([lin(lin(np.log(mk(m, "eng", L)), e, s), s, x) for L in lv], -1)
    return np.clip(K.crossing(np.log2(lv), y, np.log(mk(m, "eng", 16)))[0] - 4, -1, 2)


def verdict(meas, noise):                   # meas, noise [1 + B], draws paired
    r = lambda c: np.nanpercentile((noise - c * meas)[1:], [2.5, 97.5])
    v = "відтворює" if r(.75)[0] > 0 else "не відтворює" if r(.5)[1] < 0 else "частково" if r(1)[1] < 0 else "невизначено"
    ci = lambda z: [round(float(z[0]), 3), *(round(float(q), 3) for q in np.nanpercentile(z[1:], [2.5, 97.5]))]
    return dict(measured=ci(meas), noise=ci(noise), rest=ci(meas - noise), share=round(float(noise[0] / meas[0]), 2), verdict=v)


def fam_draws(v, ms):
    F = np.stack([v[g].mean(0) for g in K.families(ms)]); p = np.random.default_rng(1).integers(0, len(F), (v.shape[1] - 1, len(F)))
    return np.concatenate([[F[:, 0].mean()], np.take_along_axis(F[:, 1:].T, p, 1).mean(1)])


def t_int(x):
    from scipy import stats
    return [round(float(x.mean() + s * stats.t.ppf(.975, len(x) - 1) * x.std(ddof=1) / len(x) ** .5), 3) for s in (-1, 1)]


def main():
    N = load(sys.argv[1]) if len(sys.argv) > 1 else None; R = {}
    for kind in ["N1"] + (["N2_rel", "N2_abs", "N3", "N4"] if N else []):
        need = {"N1": "p2", "N2_rel": "n2_rel", "N2_abs": "n2_abs", "N3": "n3_0", "N4": "n4_0"}[kind]
        has = lambda m: (np.isfinite(T[m]["a", "eng", "", "u16"]["p2"]).all() and all(np.isfinite(T[m]["a", l, "", "u16"]["p2"]).all() for l in K.LANGS)) if N is None else m in N and len(N[m]) == 8 and all(need in x for x in N[m].values())
        for part, pool in (("slope", K.NEW), ("level", K.LEVEL12)):
            ms = [m for m in pool if has(m)]
            if len(K.families(ms)) < 2: continue
            M = V.delta(T, ms, C)[0]; Z = np.stack([[noise_delta(kind, m, l, N) for l in K.LANGS] for m in ms]); X = V.preds(T, ms)
            if part == "slope":
                for nm, lg in (("slope", False), ("slope_language_constants", True)):
                    a, b = (K.slope(q, X, ms, lg, full=True)[:, 0] for q in (M, Z)); R[f"{kind} {nm}"] = dict(verdict(a, b), models=len(ms), complete=len(ms) == len(pool))
            else:
                R[f"{kind} level"] = dict(verdict(fam_draws(M.mean(1), ms), fam_draws(Z.mean(1), ms)), models=len(ms), complete=len(ms) == len(pool), t_rest=t_int(np.array([(M - Z)[g, :, 0].mean() for g in K.families(ms)])))
    (K.HERE / "noise_verdicts.json").write_text(json.dumps(R, indent=1, ensure_ascii=False)); [print(k, v) for k, v in R.items()]


if __name__ == "__main__":
    main()
