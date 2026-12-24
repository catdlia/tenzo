#!/usr/bin/env python3
"""After the data (PLAN.md support, 24.12): why do the light llama.cpp formats agree weakly with the cache? The same comparison inside the simulator, at the same size of error.

    python scripts/bits_small_error.py          reads gguf/, wq/, data/ of results/2026-12-22_support; writes small_error.csv, small_error.json
"""
import csv
import json

import numpy as np

import bits_analyze as A
import bits_gguf as F
import bits_support as B
import bits_weights as W

GRID = (8, 11, 16, 23, 32, 64)
SUP = B.OUT


def grid_sums(d, x):
    w = {}
    for r in csv.DictReader(open(d / f"ntrexwq_{x}.csv")):
        w.setdefault(int(r["scheme"][1:]), []).append((float(r["kl_sum"]), int(r["n"])))
    return {L: np.array(w[L], float).T for L in GRID}


def main():
    data = F.read(SUP / "gguf", "cuda")
    data = {m: v for m, v in data.items() if m in F.SIX}
    ms = sorted(data)
    assert len(ms) == 6
    C, models = F.windows(), F.cache_models(ms)
    I = {k: i for i, k in enumerate(A.SUMS)}
    mean = lambda s, c: (c @ s[0]) / (c @ s[1])
    even = np.zeros((1, C.shape[1]))
    even[0, ::2] = 1
    G, S = {m: data[m][0] for m in ms}, {m: {x: grid_sums(next((SUP / "wq").glob(f"{m}.*")), x) for x in F.KEYS} for m in ms}
    cache = lambda m, c: np.stack([B.delta16(models[m], "ntrex", x, c)[0] for x in B.LANGS])
    fmt = lambda m, q, c: np.stack([F.half_log(mean(G[m][x][q], c), mean(G[m]["eng"][q], c)) for x in B.LANGS])
    lnk = lambda m, x, c: np.log(np.stack([mean(S[m][x][L], c) for L in GRID], -1))         # [draws, levels], falling

    def grid_at(m, target, c):
        """The weight grid where English loses `target` (KL per token, one value per draw); outside the grid: its end."""
        e = lnk(m, "eng", c)
        t = np.clip(np.log(target), e[:, -1], e[:, 0])
        i = np.clip((e > t[:, None]).sum(1) - 1, 0, len(GRID) - 2)
        r = np.arange(len(t))
        w = (t - e[r, i]) / (e[r, i + 1] - e[r, i])
        at = lambda y: y[r, i] * (1 - w) + y[r, i + 1] * w
        return np.stack([np.clip((at(lnk(m, x, c)) - t) / (2 * np.log(2)), -1, 2) for x in B.LANGS])

    K = np.stack([cache(m, C) for m in ms])
    half = [(even, 1 - even), (1 - even, even)]
    r = lambda P: W.corr(np.moveaxis(P, 1, -1), np.moveaxis(K, 1, -1))                      # [models, draws]
    cross = lambda f: float(np.mean([[W.corr(f(m, a)[:, 0], cache(m, b)[:, 0]) for a, b in half] for m in ms]))
    pick = np.random.default_rng(B.SEED + 6).integers(0, len(ms), (C.shape[0] - 1, len(ms)))
    draw = lambda v: np.r_[v[:, 0].mean(), v[pick, np.arange(1, C.shape[0])[:, None]].mean(-1)]
    ci = lambda v: {k: float(q) for k, q in A.ci(v).items()}
    show = lambda q: "{point:+.2f} [{lo:+.2f}, {hi:+.2f}]".format(**q)

    rows, R, out = [], {}, dict(models=ms, formats={}, weight_grid_by_level={}, weight_grid_against_cache_at_the_same_level={})
    for q in F.FORMATS:
        e = {m: mean(G[m]["eng"][q], C) for m in ms}
        beyond = [m for m in ms if np.log(e[m][0]) < lnk(m, "eng", C[:1])[0, -1]]
        a, b = r(np.stack([fmt(m, q, C) for m in ms])), r(np.stack([grid_at(m, e[m], C) for m in ms]))
        R[q] = draw(a), draw(b)
        out["formats"][q] = dict(r_format=ci(R[q][0]), r_grid=ci(R[q][1]), beyond_the_grid=beyond, kl_eng={m: float(e[m][0]) for m in ms},
                                 r_format_other_windows=cross(lambda m, c: fmt(m, q, c)), r_grid_other_windows=cross(lambda m, c: grid_at(m, mean(G[m]["eng"][q], c), c)))
        rows += [[m, q, f"{e[m][0]:.6f}", f"{a[i, 0]:.4f}", f"{b[i, 0]:.4f}", int(m in beyond)] for i, m in enumerate(ms)]
        print(f"{q:7s} r with the cache: format {show(ci(R[q][0]))}, grid at the same English error {show(ci(R[q][1]))} | other windows {out['formats'][q]['r_format_other_windows']:+.2f} {out['formats'][q]['r_grid_other_windows']:+.2f} | finer than L=64: {beyond}")
        print("        by model, format", np.round(a[:, 0], 2), "grid", np.round(b[:, 0], 2))
    for q, name in (("Q6_K", "answer"), ("Q8_0", "beside_Q8_0")):
        df, dg = R["Q4_K_M"][0] - R[q][0], R["Q4_K_M"][1] - R[q][1]
        z = ci(dg - df / 2)
        v = "мала похибка" if z["lo"] > 0 else "формат або 8-бітні активації" if z["hi"] < 0 else "не з'ясовано"
        out[name] = dict(drop_format=ci(df), drop_grid=ci(dg), grid_minus_half_format=z, answer=v)
        print(name, q, "drop of the format", show(ci(df)), "| of the grid", show(ci(dg)), "| grid - format/2", show(z), "->", v)
    for L in GRID:
        g = np.stack([[F.half_log(mean(S[m][x][L], C), mean(S[m]["eng"][L], C)) for x in B.LANGS] for m in ms])
        out["weight_grid_by_level"][L] = ci(draw(r(g)))
        line = f"L={L:3d} weights against the cache at L=16 {show(out['weight_grid_by_level'][L])}"
        try:
            s = lambda m, x: models[m].S["ntrex", "a", x, "", f"u{L}"][[I["kl"], I["n"]]]
            k = np.stack([[F.half_log(mean(s(m, x), C), mean(s(m, "eng"), C)) for x in B.LANGS] for m in ms])
            v = W.corr(np.moveaxis(g, 1, -1), np.moveaxis(k, 1, -1))
            out["weight_grid_against_cache_at_the_same_level"][L] = ci(draw(v))
            line += f", at the same L {show(ci(draw(v)))} by model {np.round(v[:, 0], 2)}"
        except KeyError as e:
            line += f", no cache rows {e}"
        print(line)
    A.write_csv(SUP / "small_error.csv", ["model", "format", "kl_eng", "r_format_cache", "r_grid_cache_same_error", "beyond_grid"], rows)
    (SUP / "small_error.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
