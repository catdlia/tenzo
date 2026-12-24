"""Sections C (simulated weights vs cache, V1-V5) and D (real llama.cpp formats, G1-G12)."""
import itertools
import numpy as np

import local_store as store
import metrics_core as core


def _corr(a, b):
    ca = a - a.mean(-1, keepdims=True)
    cb = b - b.mean(-1, keepdims=True)
    return (ca * cb).sum(-1) / np.sqrt((ca ** 2).sum(-1) * (cb ** 2).sum(-1))


def _rank(v):
    return v.argsort(-1).argsort(-1).astype(float)


def _load_sim_weights():
    wt = {}
    for rel in store.list_files("weights/pool_sim"):
        if not rel.endswith(".csv"):
            continue
        d = rel.rsplit("/", 1)[0]
        m = core.norm(store.read_json(f"{d}/meta.json")["repo"])
        t_map = {}
        for r in store.read_csv_rows(rel):
            if r["scheme"].startswith("w"):
                t_map.setdefault((r["lang"], int(r["scheme"][1:])), {})[int(r["window"])] = (float(r["n"]), float(r["kl_sum"]))
        for (l, lv), v in t_map.items():
            assert sorted(v) == list(range(32))
            wt.setdefault(m, dict(T={}))["T"]["ntrex", l, lv] = np.array([v[w] for w in range(32)])
    return wt


def run(models, nll, p2_noise) -> dict:
    res = {}
    k_codes = list(core.LANGS.values())
    g_codes = list(core.LANGS)
    al = ["eng", *k_codes]
    one = core.ONE
    rng = np.random.default_rng(0)

    # --- Section C (V1-V5): simulated weights vs cache ---
    wt = _load_sim_weights()
    ms = sorted(wt)
    assert len(ms) == 6
    fam = [models[m]["family"] for m in ms]
    dl = lambda src, m, w: np.stack([core.delta_bits(src[m], "ntrex", k, w) for k in k_codes], 1)
    w_mat = np.array([dl(wt, m, one)[0] for m in ms])
    c_mat = np.array([dl(models, m, one)[0] for m in ms])
    r_wc = _corr(w_mat, c_mat)

    w_draw = np.stack([np.bincount(i, minlength=32) for i in rng.integers(0, 32, (4000, 32))]).astype(float)
    wb = np.stack([dl(wt, m, w_draw) for m in ms])
    cb = np.stack([dl(models, m, w_draw) for m in ms])
    rb = _corr(wb, cb)
    pick = rng.integers(0, 6, (6, 4000))
    lo, hi = np.percentile(np.take_along_axis(rb, pick, 0).mean(0), [2.5, 97.5])
    res["V1"] = dict(point=float(r_wc.mean()), lo=float(lo), hi=float(hi))
    res["V2"] = dict(tinyllama_r=float(r_wc[ms.index(next(m for m in ms if "tinyllama" in m))]))

    ev = (np.arange(32) % 2 == 0)[None].astype(float)
    od = 1.0 - ev
    cross_wc = np.array([(_corr(dl(wt, m, ev), dl(models, m, od))[0] + _corr(dl(wt, m, od), dl(models, m, ev))[0]) / 2 for m in ms])
    res["V3"] = dict(point=float(cross_wc.mean()))
    oth_wc = np.array([np.mean([_corr(w_mat[i], c_mat[j]) for j in range(6) if j != i]) for i in range(6)])
    res["V4"] = dict(point=float(oth_wc.mean()))

    def text_bits(src, m, k):
        lvs = (8, 11, 16, 23, 32, 64)
        f = lambda l, lv: np.log(src[m]["T"]["ntrex", l, lv][:, 1].sum())
        y = [f(k, lv) for lv in lvs]
        t = f("eng", 16)
        x = np.log2(lvs)
        j = next((i for i in range(5) if y[i] >= t >= y[i + 1]), 4 if t < y[-1] else 0)
        return float(x[j] + (y[j] - t) * (x[j + 1] - x[j]) / (y[j] - y[j + 1]) - 4.0)

    v5 = {}
    for name, src in (("weights", wt), ("cache", models)):
        mat = np.array([[text_bits(src, m, k) for k in k_codes] for m in ms])
        b_lo, b_hi = np.percentile(mat.mean(1)[rng.integers(0, 6, (10000, 6))].mean(1), [2.5, 97.5])
        v5[name] = dict(point=float(mat.mean()), lo=float(b_lo), hi=float(b_hi))
    res["V5"] = v5

    # --- Section D (G1-G11): real llama.cpp weight formats ---
    fmts = ("Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M", "Q3_K_M", "Q2_K")
    gguf = {}
    failed_granite = None
    for d in store.list_dirs_with("weights/gguf", "meta.json"):
        name = d.split("/")[-1]
        meta = store.read_json(f"{d}/meta.json")
        if "failed" in name:
            if "granite" in name:
                f_arr = {}
                for l in al:
                    for r in store.read_csv_rows(f"{d}/ntrexgguf_{l}.csv"):
                        f_arr.setdefault((l, r["scheme"]), np.full((32, 3), np.nan))[int(r["window"])] = (
                            float(r["n"]), float(r["kl_sum"]), float(r["nfp"])
                        )
                failed_granite = f_arr
            continue
        if not name.endswith(".cuda"):
            continue
        repo = core.norm(meta.get("repo") or meta["model"])
        arr = {}
        for l in al:
            for r in store.read_csv_rows(f"{d}/ntrexgguf_{l}.csv"):
                arr.setdefault((l, r["scheme"]), np.full((32, 3), np.nan))[int(r["window"])] = (
                    float(r["n"]), float(r["kl_sum"]), float(r["nfp"])
                )
        assert all(np.isfinite(arr[l, f]).all() for l in al for f in fmts), name
        gguf[repo] = arr

    gms = sorted(gguf)
    assert len(gms) == 6
    gfam = [models[m]["family"] for m in gms]
    rng_g = np.random.default_rng(0)
    w_g = np.stack([np.bincount(i, minlength=32) for i in rng_g.integers(0, 32, (4000, 32))]).astype(float)
    pick_g = rng_g.integers(0, 6, (6, 4000))
    kl = lambda m, l, f, w: (w @ gguf[m][l, f][:, 1]) / (w @ gguf[m][l, f][:, 0])
    dg = lambda m, f, w: np.clip(np.stack([0.5 * np.log2(kl(m, k, f, w) / kl(m, "eng", f, w)) for k in k_codes], 1), -1, 2)
    c_g = np.array([dl(models, m, one)[0] for m in gms])
    cb_g = np.stack([dl(models, m, w_g) for m in gms])

    by_fmt = {}
    for f in fmts:
        g = np.array([dg(m, f, one)[0] for m in gms])
        r = _corr(g, c_g)
        rb_f = _corr(np.stack([dg(m, f, w_g) for m in gms]), cb_g)
        f_lo, f_hi = np.percentile(np.take_along_axis(rb_f, pick_g, 0).mean(0), [2.5, 97.5])
        by_fmt[f] = (g, r, float(f_lo), float(f_hi))

    g4, r4, lo4, hi4 = by_fmt["Q4_K_M"]
    rho4 = _corr(_rank(g4), _rank(c_g))
    cross4 = np.array([(_corr(dg(m, "Q4_K_M", ev), dl(models, m, od))[0] + _corr(dg(m, "Q4_K_M", od), dl(models, m, ev))[0]) / 2 for m in gms])
    chars = core.ntrex_chars()
    f_feat = lambda j: np.array([[np.log(nll[m, "ntrex", k][j] / chars[k] / (nll[m, "ntrex", "eng"][j] / chars["eng"])) for k in k_codes] for m in gms])
    slope_p = core.d6_fit(g4, f_feat(0), f_feat(1), gfam, nb=2000)["plain"]
    ok = lo4 > 0.5 and (rho4 > 0).sum() >= 5 and slope_p["lo"] > 0 and all(v > 0 for v in slope_p["without_family"].values()) and cross4.mean() > 0.5
    verdict = "refuted" if hi4 < 0.5 or slope_p["hi"] * np.log(2) < 0.05 else "confirmed" if ok else "undetermined"

    res["G1"] = dict(verdict=verdict)
    res["G2"] = dict(
        point=float(r4.mean()), lo=lo4, hi=hi4,
        by_model={m: float(v) for m, v in zip(gms, r4)},
    )
    res["G3"] = dict(point=float(cross4.mean()))
    res["G4"] = dict(point=float(slope_p["coef"]), lo=float(slope_p["lo"]), hi=float(slope_p["hi"]))
    res["G5"] = {f: dict(point=float(by_fmt[f][1].mean()), lo=by_fmt[f][2], hi=by_fmt[f][3]) for f in fmts if f != "Q4_K_M"}

    # G6: Granite failed fp16 run vs passed fp32 run
    g_key = next(m for m in gms if "granite" in m)
    assert failed_granite is not None
    nonfinite_windows = {(l, w_i) for l in al for f in fmts for w_i in range(32) if not np.isfinite(failed_granite[l, f][w_i, 1])}
    nonfinite = len(nonfinite_windows)
    max_shift = 0.0
    for k in k_codes:
        valid = np.isfinite(failed_granite[k, "Q4_K_M"][:, 1]) & np.isfinite(failed_granite["eng", "Q4_K_M"][:, 1])
        w_v = valid[None].astype(float)
        d_fail = float(np.clip(0.5 * np.log2(((w_v @ failed_granite[k, "Q4_K_M"][:, 1]) / (w_v @ failed_granite[k, "Q4_K_M"][:, 0])) / ((w_v @ failed_granite["eng", "Q4_K_M"][:, 1]) / (w_v @ failed_granite["eng", "Q4_K_M"][:, 0]))), -1, 2)[0])
        d_pass = float(np.clip(0.5 * np.log2(((w_v @ gguf[g_key][k, "Q4_K_M"][:, 1]) / (w_v @ gguf[g_key][k, "Q4_K_M"][:, 0])) / ((w_v @ gguf[g_key]["eng", "Q4_K_M"][:, 1]) / (w_v @ gguf[g_key]["eng", "Q4_K_M"][:, 0]))), -1, 2)[0])
        max_shift = max(max_shift, abs(d_pass - d_fail))
    res["G6"] = dict(failed_nonfinite_cells=nonfinite, q4_k_m_max_shift_bits=float(max_shift))

    # G7: r beyond output sensitivity
    ns = np.array([[0.5 * np.log2((1.0 - p2_noise[m, "ntrex", k]) / (1.0 - p2_noise[m, "ntrex", "eng"])) for k in k_codes] for m in gms])
    rn = _corr(ns, c_g)
    diff_b = _corr(np.stack([dg(m, "Q4_K_M", w_g) for m in gms]), cb_g) - np.stack([_corr(ns[i][None], cb_g[i]) for i in range(6)])
    d_lo, d_hi = np.percentile(np.take_along_axis(diff_b, pick_g, 0).mean(0), [2.5, 97.5])
    res["G7"] = dict(point=float((r4 - rn).mean()), lo=float(d_lo), hi=float(d_hi))

    # G8 & G9: Table 1 same-text KL ratio
    ii = rng_g.integers(0, 6, (10000, 6))
    cols = {
        "tokens": lambda m, l: nll[m, "ntrex", l][1],
        "cache": lambda m, l: models[m]["T"]["ntrex", l, 16][:, 1].sum(),
        "weights": lambda m, l: wt[m]["T"]["ntrex", l, 16][:, 1].sum(),
        "Q4_K_M": lambda m, l: gguf[m][l, "Q4_K_M"][:, 1].sum(),
    }
    g8 = {}
    ln_means = {}
    for nm, fn in cols.items():
        mat = np.array([[np.log(fn(m, k) / fn(m, "eng")) for k in k_codes] for m in gms])
        b_lo, b_hi = np.exp(np.percentile(mat.mean(1)[ii].mean(1), [2.5, 97.5]))
        g8[nm] = dict(point=float(np.exp(mat.mean())), lo=float(b_lo), hi=float(b_hi), uk=float(np.exp(mat[:, g_codes.index("UK")].mean())), below_1=int((mat < 0).sum()))
        ln_means[nm] = float(mat.mean())
    g8["token_share_cache_lnkl"] = ln_means["tokens"] / ln_means["cache"]
    res["G8"] = g8

    g9 = {}
    for f in fmts:
        if f == "Q4_K_M":
            continue
        mat = np.array([[np.log(gguf[m][k, f][:, 1].sum() / gguf[m]["eng", f][:, 1].sum()) for k in k_codes] for m in gms])
        b_lo, b_hi = np.exp(np.percentile(mat.mean(1)[ii].mean(1), [2.5, 97.5]))
        g9[f] = dict(point=float(np.exp(mat.mean())), lo=float(b_lo), hi=float(b_hi), below_1=int((mat < 0).sum()))
    res["G9"] = g9

    # G10: margin without one model / language
    wg = np.stack([dg(m, "Q4_K_M", w_g) for m in gms])

    def lim(r_idx, c_idx):
        b = _corr(wg[r_idx][:, :, c_idx], cb_g[r_idx][:, :, c_idx])
        pk = np.random.default_rng(1).integers(0, len(r_idx), (len(r_idx), 4000))
        lo_l, hi_l = np.percentile(np.take_along_axis(b, pk, 0).mean(0), [2.5, 97.5])
        return dict(point=float(_corr(g4[r_idx][:, c_idx], c_g[r_idx][:, c_idx]).mean()), lo=float(lo_l), hi=float(hi_l))

    no_model = {gms[i]: lim([j for j in range(6) if j != i], list(range(7))) for i in range(6)}
    tiny_k = next(m for m in gms if "tinyllama" in m)
    other_los = [v["lo"] for m, v in no_model.items() if m != tiny_k]
    no_uk = lim(list(range(6)), [j for j, l in enumerate(g_codes) if l != "UK"])
    res["G10"] = dict(
        other_five_lo_min=min(other_los),
        other_five_lo_max=max(other_los),
        without_uk_lo=no_uk["lo"],
        without_tinyllama=no_model[tiny_k],
    )

    # G11: split-half reliability (Spearman-Brown, 200 random splits)
    rg = np.random.default_rng(4)
    w_half = np.stack([rg.permuted(np.arange(32)) < 16 for _ in range(200)]).astype(float)
    f_rel = lambda q, w: np.transpose(np.stack([np.stack([0.5 * np.log2(((w @ gguf[m][l, q][:, 1]) / (w @ gguf[m][l, q][:, 0])) / ((w @ gguf[m]["eng", q][:, 1]) / (w @ gguf[m]["eng", q][:, 0]))) for l in k_codes]) for m in gms]), (0, 2, 1))
    vals = []
    for q in fmts:
        a = _corr(f_rel(q, w_half), f_rel(q, 1.0 - w_half)).mean(1)
        sb = 2.0 * a / (1.0 + a)
        vals.extend(sb.tolist())
    res["G11"] = dict(min=float(min(vals)), max=float(max(vals)))

    # G12: order of languages without every pair of languages (21 pairs), exact recount_drop_two.py
    rng_12 = np.random.default_rng(0)
    n_12 = 4000
    w_12 = np.vstack([np.ones(32), rng_12.multinomial(32, np.ones(32) / 32, n_12)])
    c_12 = np.stack([np.stack([core.delta_bits(models[m], "ntrex", k, w_12) for k in k_codes], 1) for m in ms])
    kl_12 = lambda m, l: (w_12 @ gguf[m][l, "Q4_K_M"][:, 1]) / (w_12 @ gguf[m][l, "Q4_K_M"][:, 0])
    z_12 = {
        "grid": np.stack([np.stack([core.delta_bits(wt[m], "ntrex", k, w_12) for k in k_codes], 1) for m in ms]),
        "Q4_K_M": np.stack([np.clip(np.stack([0.5 * np.log2(kl_12(m, k) / kl_12(m, "eng")) for k in k_codes], 1), -1, 2) for m in ms]),
    }
    all6 = list(range(len(ms)))
    tiny_idx = next(i for i, m in enumerate(ms) if "tinyllama" in m)
    no_tiny = [i for i in all6 if i != tiny_idx]

    def _drop_stat(z, keep, who):
        r = _corr(z[who][:, :, keep], c_12[who][:, :, keep])
        pk = np.random.default_rng(1).integers(0, len(who), (len(who), n_12))
        b = np.take_along_axis(r[:, 1:], pk, 0).mean(0)
        return dict(point=float(r[:, 0].mean()), lo=float(np.percentile(b, 2.5)), hi=float(np.percentile(b, 97.5)), by_idx=[float(v) for v in r[:, 0]])

    g12 = {}
    for zname, z in z_12.items():
        all_pairs_res = []
        by_key = {}
        for p in itertools.combinations(range(7), 2):
            keep = [i for i in range(7) if i not in p]
            a_st = _drop_stat(z, keep, all6)
            b_st = _drop_stat(z, keep, no_tiny)
            key = f"{g_codes[p[0]]}-{g_codes[p[1]]}"
            all_pairs_res.append((a_st["point"], b_st["point"], b_st["lo"]))
            if key in ("DE-UK", "CS-PL"):
                by_key[key] = dict(all6=dict(point=a_st["point"], lo=a_st["lo"], hi=a_st["hi"]), no_tinyllama=dict(point=b_st["point"], lo=b_st["lo"], hi=b_st["hi"]), tinyllama=a_st["by_idx"][tiny_idx])
        g12[zname] = dict(
            **by_key,
            n_pairs=len(all_pairs_res),
            all6_min=float(min(x[0] for x in all_pairs_res)),
            all6_max=float(max(x[0] for x in all_pairs_res)),
            no_tiny_min=float(min(x[1] for x in all_pairs_res)),
            no_tiny_lo_min=float(min(x[2] for x in all_pairs_res)),
        )
    res["G12"] = g12
    return res
