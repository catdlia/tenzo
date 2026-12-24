"""Sections A (same text, Pool A + big models + audit checks) and B (per token, rule B1 + Pool A)."""
import collections
import csv
import pathlib
import numpy as np
from scipy.stats import t as tdist

import local_store as store
import metrics_core as core

POOL_A_DIRS = (
    "eurollm-1.7b.legacy32 smollm3-3b.legacy32 gemma-3-4b-pt.legacy32 gemma-3-12b-pt.legacy32 "
    "llama-3.1-8b.legacy32 llama-3.2-3b.legacy32 qwen3-1.7b.legacy32 qwen3-14b.legacy32 "
    "olmo-2-1b.fp32 gemma-2-9b-it.legacy32 falcon3-3b.legacy32 gemma-2-2b-it.legacy32 "
    "gemma-3-4b-it.legacy32 granite-3.3-2b.legacy32 llama-3.2-1b.legacy32 mistral-7b.legacy32 "
    "phi-4-mini.legacy32 salamandra-2b.legacy32 tinyllama-1.1b.fp32"
).split()


def _load_b1_pool():
    out, rots = {}, collections.defaultdict(dict)
    for d in store.list_dirs_with("cache/b1", "windows.csv"):
        meta = store.read_json(f"{d}/meta.json")
        t_map = collections.defaultdict(dict)
        for r in store.read_csv_rows(f"{d}/windows.csv"):
            t_map[r["corpus"], r["variant"], r["lang"], r["partner"], r["scheme"]][int(r["window"])] = (
                float(r["n"]),
                float(r["kl"]),
            )
        t_arr = {k: np.array([v[w] for w in range(len(v))]) for k, v in t_map.items()}
        name = d.split("/")[-1]
        if name[:-1].endswith(".rot"):
            rots[name[:-5]][name[-1]] = t_arr
            continue
        lstar = store.read_json(f"{d}/lstar.json") if store.exists(f"{d}/lstar.json") else {}
        out[name] = dict(family=meta["family"], pool=meta["pool"], T=t_arr, lstar=lstar)
    for m in out:
        r = rots.get(m, {})
        t_arr = out[m]["T"]
        out[m]["T3"] = None
        if len(r) == 2:
            ks = [k for k in t_arr if all(k in x for x in r.values()) and k[4].startswith("u")]
            out[m]["T3"] = {
                k: np.stack([t_arr[k][:, 0], np.mean([t_arr[k][:, 1]] + [x[k][:, 1] for x in r.values()], 0)], 1)
                for k in ks
            }
    return out


def _bits_delta(t_arr, corpus, var, lang, tgt, w):
    grid = core.GRID_FLORES if corpus == "flores" else core.GRID_NTREX
    ep = "" if var == "a" else lang
    lvs = [lv for lv in grid if (corpus, var, lang, ep, f"u{lv}") in t_arr and (corpus, var, "eng", ep, f"u{lv}") in t_arr]
    f = lambda lg, p: np.stack([np.log((w @ t_arr[corpus, var, lg, p, f"u{lv}"][:, 1]) / (w @ t_arr[corpus, var, lg, p, f"u{lv}"][:, 0])) for lv in lvs], 1)
    y = f(lang, ep)
    e = f("eng", ep)
    target = e[:, lvs.index(tgt)]
    b, _ = core.crossing(np.log2(lvs), y, target)
    be, _ = core.crossing(np.log2(lvs), e, target)
    return b - be


def _load_win_table(rel_dir, corpus="ntrex"):
    t_map = {}
    for r in store.read_csv_rows(f"{rel_dir}/windows.csv"):
        if r["corpus"] == corpus and r["variant"] == "a" and not r["partner"] and r["scheme"].startswith("u"):
            t_map.setdefault((r["lang"], int(r["scheme"][1:])), np.full((32, 2), np.nan))[int(r["window"])] = (
                float(r["n"]),
                float(r["kl"]),
            )
    assert all(np.isfinite(v).all() for v in t_map.values()), rel_dir
    return t_map, store.read_json(f"{rel_dir}/meta.json")["family"]


def _cross_ref(t_map, ref, w):
    all_langs = ("eng", "deu", "ces", "pol", "bul", "ukr", "tur", "ell")
    t = np.log(w @ t_map[ref, 16][:, 1])
    out = []
    for lang in all_langs:
        s = sorted(lv for x, lv in t_map if x == lang)
        x = np.log2(s)
        y = np.stack([np.log(w @ t_map[lang, lv][:, 1]) for lv in s], 1)
        i = np.clip((y > t[:, None]).cumsum(1).argmax(1), 0, len(s) - 2)
        i = np.where((y > t[:, None]).any(1), i, 0)
        k = np.arange(len(y))
        b = x[i] + (y[k, i] - t) / (y[k, i] - y[k, i + 1]) * (x[i + 1] - x[i])
        out.append(b - 4)
    return np.stack(out)


def _compute_surcharge_csv(models, nll, out_dir: pathlib.Path):
    g_codes = ["EN", *core.LANGS]
    code_map = {"EN": "eng", **core.LANGS}
    lvs = (8, 11, 16, 23, 32, 64)
    cells = core.pool_a_cells(models, nll)
    ms = [m for m in sorted({r[1] for r in cells}) if sum(r[1] == m for r in cells) == 7]
    fam = np.array([models[m]["family"] for m in ms])
    uniq_fams = sorted(set(fam))
    y_mat = np.array([
        [[float(core.lkl(models[m], "ntrex", code_map[l], lv, core.ONE)[0]) if ("ntrex", code_map[l], lv) in models[m]["T"] else np.nan for lv in lvs] for l in g_codes]
        for m in ms
    ])
    t_mat = np.array([[np.log(nll[m, "ntrex", code_map[l]][1] / nll[m, "ntrex", "eng"][1]) for l in g_codes] for m in ms])

    def bits_fn(i, j, add):
        keep = ~np.isnan(y_mat[i, j])
        b = float(core.crossing(np.log2(np.array(lvs)[keep]), (y_mat[i, j][keep] + add)[None], y_mat[i, 0, 2:3])[0][0])
        assert np.isfinite(b), (ms[i], g_codes[j])
        return b - 4.0

    rng = np.random.default_rng(0)
    ix = rng.integers(0, len(uniq_fams), (10000, len(uniq_fams)))
    fm = lambda z: np.array([z[fam == f].mean(0) for f in uniq_fams])
    rows = []
    for j, l in enumerate(g_codes[1:], 1):
        tot = np.array([bits_fn(i, j, t_mat[i, j]) for i in range(len(ms))])
        tok = t_mat[:, j] / np.log(4)
        per = np.array([bits_fn(i, j, 0.0) for i in range(len(ms))])
        rest = tot - tok
        for i, m in enumerate(ms):
            rows.append(dict(kind="model", name=m, family=fam[i], lang=l, total=tot[i], tokens=tok[i], rest=rest[i], per_token=per[i], lo="", hi="", rest_lo="", rest_hi=""))
        q = {n: fm(z) for n, z in dict(total=tot, tokens=tok, rest=rest, per_token=per).items()}
        ci_fn = lambda n: np.percentile(q[n][ix].mean(1), [2.5, 97.5])
        rows.append(dict(kind="mean", name=f"{len(ms)} models", family=f"{len(uniq_fams)} families", lang=l, **{n: float(v.mean()) for n, v in q.items()}, lo=float(ci_fn("total")[0]), hi=float(ci_fn("total")[1]), rest_lo=float(ci_fn("rest")[0]), rest_hi=float(ci_fn("rest")[1])))

    kl_rows = []
    for j, l in enumerate(g_codes):
        for k, lv in enumerate(lvs):
            for kind, add in (("token", 0 * t_mat[:, j]), ("text", t_mat[:, j])):
                z = y_mat[:, j, k] - y_mat[:, 0, 2] + add
                if (~np.isnan(z)).all():
                    kl_rows.append(dict(measure=kind, lang=l, levels=lv, bits=float(np.log2(lv)), kl_ratio=float(np.exp(fm(z).mean()))))

    out_dir.mkdir(parents=True, exist_ok=True)
    fmt = lambda v: f"{v:.4f}" if isinstance(v, (float, np.floating)) else v
    surcharge_path = out_dir / "fig_surcharge.csv"
    with open(surcharge_path, "w", newline="", encoding="utf-8") as h:
        w = csv.DictWriter(h, list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows({k: fmt(v) for k, v in r.items()} for r in rows)
    kl_path = out_dir / "fig_kl_bits.csv"
    with open(kl_path, "w", newline="", encoding="utf-8") as h:
        w = csv.DictWriter(h, list(kl_rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows({k: fmt(v) for k, v in r.items()} for r in kl_rows)
    return rows, kl_rows, surcharge_path


def _load_big_model(rel_dir, drop=None):
    langs = ("deu", "ces", "pol", "bul", "ukr", "tur", "ell")
    lvs = (8, 11, 16, 23, 32, 64)
    w_map = {}
    for r in store.read_csv_rows(f"{rel_dir}/windows.csv"):
        if r["corpus"] == "ntrex" and r["variant"] == "a" and not r["partner"] and r["scheme"].startswith("u"):
            w_map.setdefault((r["lang"], r["scheme"]), {})[int(r["window"])] = (float(r["n"]), float(r["kl"]))
    a = {k: np.array([v[i] for i in range(32)]) for k, v in w_map.items()}
    lv_avail = [x for x in lvs if ("eng", f"u{x}") in a]
    keep = np.array([i for i in range(32) if i != drop])
    rng = np.random.default_rng(0)
    ix = np.vstack([keep, keep[rng.integers(0, len(keep), (2000, len(keep)))]])
    out = {}
    for text in (0, 1):
        f = lambda l, x: np.log(a[l, f"u{x}"][ix, 1].sum(1) / (1.0 if text else a[l, f"u{x}"][ix, 0].sum(1)))
        e = f("eng", 16)
        out[text] = np.array([core.crossing(np.log2(lv_avail), np.stack([f(l, x) for x in lv_avail], 1), e)[0] - 4.0 for l in langs])
    out["eng_kl16"] = a["eng", "u16"][:, 1]
    return out


def run(models, nll, derived_dir: pathlib.Path) -> dict:
    res = {}
    rows, kl_rows, surcharge_path = _compute_surcharge_csv(models, nll, derived_dir)
    res["_surcharge_csv"] = str(surcharge_path)

    m_rows = [r for r in rows if r["kind"] == "model"]
    ms = sorted({r["name"] for r in m_rows})
    fam = {r["name"]: r["family"] for r in m_rows}
    u_fams = sorted(set(fam.values()))
    langs_card = ("DE", "CS", "PL", "BG", "UK", "TR", "EL")
    ix = np.random.default_rng(0).integers(0, len(u_fams), (20000, len(u_fams)))

    def pool(key, ls):
        v = {m: np.mean([float(r[key]) for r in m_rows if r["name"] == m and r["lang"] in ls]) for m in ms}
        return np.array([np.mean([v[m] for m in ms if fam[m] == u]) for u in u_fams])

    def stat(f):
        b = f[ix].mean(1)
        return dict(point=float(f.mean()), lo=float(np.percentile(b, 2.5)), hi=float(np.percentile(b, 97.5)))

    res["A1"] = stat(pool("total", langs_card))
    res["A2"] = stat(pool("tokens", langs_card))
    rest_s = stat(pool("rest", langs_card))
    rest_s["neg_cells"] = sum(float(r["rest"]) < 0 for r in m_rows)
    rest_s["total_cells"] = len(m_rows)
    res["A3"] = rest_s
    res["A4"] = dict(neg_cells=sum(float(r["total"]) < 0 for r in m_rows), total_cells=len(m_rows))

    uk_rest = pool("rest", ("UK",))
    uk_h = tdist.ppf(0.975, len(u_fams) - 1) * uk_rest.std(ddof=1) / len(u_fams) ** 0.5
    res["A5"] = dict(
        total=stat(pool("total", ("UK",))),
        tokens=float(pool("tokens", ("UK",)).mean()),
        rest=stat(uk_rest),
        rest_t_lo=float(uk_rest.mean() - uk_h),
        rest_t_hi=float(uk_rest.mean() + uk_h),
    )
    res["A6"] = {l: float(pool("total", (l,)).mean()) for l in langs_card}
    slav = ("CS", "PL", "BG", "UK")
    res["A7"] = dict(total=stat(pool("total", slav) - pool("total", ("TR",))), rest=stat(pool("rest", slav) - pool("rest", ("TR",))))

    z_kl = {(r["measure"], r["lang"]): float(r["kl_ratio"]) for r in kl_rows if r["levels"] == 16}
    res["A8"] = dict(
        text_uk=z_kl["text", "UK"],
        text_7=float(np.exp(np.mean([np.log(z_kl["text", l]) for l in langs_card]))),
        token_uk=z_kl["token", "UK"],
        token_7=float(np.exp(np.mean([np.log(z_kl["token", l]) for l in langs_card]))),
    )

    # Audit extra checks: alternative references (A3a), measured slope (A3b), without instruct (A3c), 24 models (A9a)
    all_langs = ("eng", "deu", "ces", "pol", "bul", "ukr", "tur", "ell")
    d_tbl, fam_tbl = {}, {}
    for m in POOL_A_DIRS:
        rel = next(d for d in (f"cache/support/{m}", f"cache/b1/{m}") if store.exists(f"{d}/windows.csv"))
        d_tbl[m], fam_tbl[m] = _load_win_table(rel, "ntrex")

    def fb(vals, mlist):
        fams = sorted({fam_tbl[m] for m in mlist})
        f = np.array([np.mean([x for x, m in zip(vals, mlist) if fam_tbl[m] == u]) for u in fams])
        b = f[np.random.default_rng(0).integers(0, len(f), (10000, len(f)))].mean(1)
        return dict(point=float(f.mean()), lo=float(np.percentile(b, 2.5)), hi=float(np.percentile(b, 97.5)))

    def rest_for(mlist, ref, measured_slope=False):
        tot = np.stack([_cross_ref(d_tbl[m], ref, core.ONE)[:, 0] for m in mlist])
        n_tok = np.array([[d_tbl[m][l, 16][:, 0].sum() for l in all_langs] for m in mlist])
        k = np.log(4.0)
        if measured_slope:
            k = np.array([np.mean([np.log(d_tbl[m][l, 16][:, 1].sum() / d_tbl[m][l, 32][:, 1].sum()) for l in all_langs]) for m in mlist])[:, None]
        return tot, tot - np.log(n_tok / n_tok[:, [all_langs.index(ref)]]) / k

    a3a = {}
    for ref in ("deu", "ces", "ell"):
        other = [i for i, l in enumerate(all_langs) if l not in ("eng", ref)]
        _, r_mat = rest_for(POOL_A_DIRS, ref)
        a3a[ref] = fb(r_mat[:, other].mean(1), POOL_A_DIRS)
    res["A3a"] = a3a

    _, r_meas = rest_for(POOL_A_DIRS, "eng", measured_slope=True)
    res["A3b"] = fb(r_meas[:, 1:].mean(1), POOL_A_DIRS)

    tuned = ("gemma-2-2b-it", "gemma-2-9b-it", "gemma-3-4b-it", "phi-4-mini")
    no_it = [m for m in POOL_A_DIRS if not m.startswith(tuned)]
    _, r_noit = rest_for(no_it, "eng")
    s_noit = fb(r_noit[:, 1:].mean(1), no_it)
    s_noit["models"] = len(no_it)
    res["A3c"] = s_noit

    for bname in ("falcon3-10b", "olmo-2-13b", "nemo-12b", "phi-4-14b", "gemma-3-27b-pt"):
        key = "gemma-3-27b" if bname == "gemma-3-27b-pt" else bname
        d_tbl[key], fam_tbl[key] = _load_win_table(f"cache/large_models/{bname}.legacy32", "ntrex")
    all24 = list(d_tbl)
    t24, r24 = rest_for(all24, "eng")
    res["A9a"] = dict(models=len(all24), families=len({fam_tbl[m] for m in all24}), total=fb(t24[:, 1:].mean(1), all24), rest=fb(r24[:, 1:].mean(1), all24))

    # Big models: A9, A10, B8
    t_crit = {4: 3.182, 6: 2.571}
    ti = lambda vals: dict(
        point=float(np.mean(vals)),
        lo=float(np.mean(vals) - t_crit[len(vals)] * np.std(vals, ddof=1) / len(vals) ** 0.5),
        hi=float(np.mean(vals) + t_crit[len(vals)] * np.std(vals, ddof=1) / len(vals) ** 0.5),
    )
    big_map = dict(Falcon3="falcon3-10b", OLMo2="olmo-2-13b", Nemo="nemo-12b", Phi4="phi-4-14b", Gemma3="gemma-3-12b-pt", Qwen3="qwen3-14b")
    big_m = {k: _load_big_model(f"cache/large_models/{v}.legacy32") for k, v in big_map.items()}
    res["A10"] = {
        **ti([big_m[k][1][:, 0].mean() for k in big_m]),
        "neg_cells": sum(int((big_m[k][1][:, 0] < 0).sum()) for k in big_m),
        "total_cells": 42,
    }
    m27 = _load_big_model("cache/large_models/gemma-3-27b-pt.legacy32")
    m27_no16 = _load_big_model("cache/large_models/gemma-3-27b-pt.legacy32", drop=16)
    e16 = m27["eng_kl16"]
    ci27 = lambda v: dict(point=float(v[:, 0].mean()), lo=float(np.nanpercentile(v.mean(0), 2.5)), hi=float(np.nanpercentile(v.mean(0), 97.5)))
    res["A9"] = dict(
        all=ci27(m27[1]),
        window16_share_en_kl=float(e16[16] / e16.sum()),
        without_w16=ci27(m27_no16[1]),
    )
    res["B8"] = dict(
        qwen3_14b=ci27(big_m["Qwen3"][0]),
        gemma3_12b=ci27(big_m["Gemma3"][0]),
        gemma3_27b=ci27(m27[0]),
        gemma3_27b_no16=ci27(m27_no16[0]),
    )

    # A11: Polish and Czech (and remaining 5 languages) on NTREX vs WMT24++ for shared Pool A models (recount_nbsp.py)
    lvs_a11 = (8, 11, 16, 23, 32, 64)
    g_a11 = {"EN": "eng", **core.LANGS}
    ms_a11 = [
        m for m in ms
        if all((c, l, 16) in models[m]["T"] and (m, c, l) in nll for c in ("ntrex", "wmt24pp") for l in g_a11.values())
    ]
    fams_a11 = [models[m]["family"] for m in ms_a11]
    u_a11 = sorted(set(fams_a11))
    rng_a11 = np.random.default_rng(0)
    w_a11 = np.vstack([np.ones(32), rng_a11.multinomial(32, np.ones(32) / 32, 4000)])
    fw_a11 = np.vstack([np.ones(len(u_a11)), rng_a11.multinomial(len(u_a11), np.ones(len(u_a11)) / len(u_a11), 4000)])
    d_a11 = {}
    for c in ("ntrex", "wmt24pp"):
        for m in ms_a11:
            e = core.lkl(models[m], c, "eng", 16, w_a11)
            for l, k in core.LANGS.items():
                lv = [x for x in lvs_a11 if (c, k, x) in models[m]["T"]]
                add = np.log(nll[m, c, k][1] / nll[m, c, "eng"][1])
                d_a11[c, m, l] = core.crossing(np.log2(lv), np.stack([core.lkl(models[m], c, k, x, w_a11) for x in lv], -1) + add, e)[0] - 4.0

    def _fm_a11(fn):
        z = np.array([np.mean([fn(m) for m, g in zip(ms_a11, fams_a11) if g == u], 0) for u in u_a11])
        p = z.mean(0)
        fw = np.einsum("fu,uf->f", fw_a11, z) / len(u_a11)
        return dict(
            point=float(p[0]),
            win_lo=float(np.nanpercentile(p[1:], 2.5)),
            win_hi=float(np.nanpercentile(p[1:], 97.5)),
            lo=float(np.nanpercentile(fw[1:], 2.5)),
            hi=float(np.nanpercentile(fw[1:], 97.5)),
        )

    other_diffs = [_fm_a11(lambda m, l=l: d_a11["ntrex", m, l] - d_a11["wmt24pp", m, l])["point"] for l in ("DE", "BG", "UK", "TR", "EL")]
    res["A11"] = dict(
        n_models=len(ms_a11),
        n_families=len(u_a11),
        PL=dict(
            ntrex=_fm_a11(lambda m: d_a11["ntrex", m, "PL"]),
            wmt24pp=_fm_a11(lambda m: d_a11["wmt24pp", m, "PL"]),
            diff=_fm_a11(lambda m: d_a11["ntrex", m, "PL"] - d_a11["wmt24pp", m, "PL"]),
        ),
        CS=dict(
            ntrex=_fm_a11(lambda m: d_a11["ntrex", m, "CS"]),
            wmt24pp=_fm_a11(lambda m: d_a11["wmt24pp", m, "CS"]),
            diff=_fm_a11(lambda m: d_a11["ntrex", m, "CS"] - d_a11["wmt24pp", m, "CS"]),
        ),
        other_diff_min=float(min(other_diffs)),
        other_diff_max=float(max(other_diffs)),
    )

    # A12 (D-A11): surcharge when English is the translation (six models <= 4B; CS, DE, TR, PL, UK)
    res["A12"] = _compute_a12()

    # Rule B1 (primary pool)
    bm = _load_b1_pool()
    rng_b = np.random.default_rng(0)
    w_b = np.stack([np.bincount(r, minlength=32) for r in rng_b.integers(0, 32, (10000, 32))]).astype(float)
    healthy = [m for m in bm if bm[m]["pool"]]
    has = lambda m, l: all(("ntrex", v, x, "" if v == "a" else l, "u16") in bm[m]["T"] for v in "ab" for x in (l, "eng"))
    b1_out = {}
    for lang in ("ukr", "pol", "ces", "tur", "bul", "deu", "ell"):
        plist = [m for m in healthy if has(m, lang)]
        fams = sorted({bm[m]["family"] for m in plist})
        f_mat = np.stack([np.bincount(r, minlength=len(fams)) for r in np.random.default_rng(2).integers(0, len(fams), (10000, len(fams)))]).astype(float)
        pts, bts = [], []
        for m in plist:
            t3 = bm[m]["T3"]
            t_use = t3 if t3 and ("ntrex", "a", lang, "", "u16") in t3 else bm[m]["T"]
            pts.append(float(_bits_delta(t_use, "ntrex", "a", lang, 16, core.ONE)[0]))
            bts.append(_bits_delta(t_use, "ntrex", "a", lang, 16, w_b))
        pts, bts = np.array(pts), np.stack(bts)
        fi = np.array([fams.index(bm[m]["family"]) for m in plist])
        fm = np.array([pts[fi == i].mean() for i in range(len(fams))])
        fb_m = np.stack([bts[fi == i].mean(0) for i in range(len(fams))], 1)
        boot = (f_mat * fb_m).sum(1) / f_mat.sum(1)
        lo, hi = core.ci(boot)
        share = float((pts > 0).mean())
        verdict = "refuted" if hi < 0.1 else "confirmed" if lo > 0 and share >= 0.75 else "inconclusive"
        b1_out[lang] = dict(point=float(fm.mean()), lo=lo, hi=hi, n_models=len(plist), n_families=len(fams), verdict=verdict)
    res["B1"] = b1_out["ukr"]
    res["B2"] = {l: b1_out[l] for l in ("pol", "ces", "tur")}
    res["B3"] = {l: b1_out[l] for l in ("bul", "deu", "ell")}

    # Pool A per token (B4-B7)
    uk_pt = pool("per_token", ("UK",))
    uk_pt_h = tdist.ppf(0.975, len(u_fams) - 1) * uk_pt.std(ddof=1) / len(u_fams) ** 0.5
    res["B4"] = {**stat(uk_pt), "t_lo": float(uk_pt.mean() - uk_pt_h), "t_hi": float(uk_pt.mean() + uk_pt_h)}
    res["B5"] = {**stat(pool("per_token", langs_card)), "neg_cells": sum(float(r["per_token"]) < 0 for r in m_rows), "total_cells": len(m_rows)}

    def loo_low(k, ls, keep):
        g = pool(k, ls)[keep]
        pick = np.random.default_rng(1).integers(0, len(g), (4000, len(g)))
        return float(np.percentile(g[pick].mean(1), 2.5))

    b6 = {}
    for k in ("per_token", "rest"):
        lows = [loo_low(k, tuple(x for x in langs_card if x != l), np.array([u != o for u in u_fams])) for l in langs_card for o in u_fams]
        b6[k] = dict(pos=sum(x > 0 for x in lows), total=len(lows))
    res["B6"] = b6

    fam_pt = pool("per_token", langs_card)
    below = {u: float(v) for u, v in zip(u_fams, fam_pt) if v < 0.1}
    res["B7"] = dict(count=len(below), total=len(u_fams), families=below)
    return res


def _draws_a12(rng, b_draws=10000, nw=32):
    idx = rng.integers(0, nw, (b_draws, nw))
    c_mat = np.zeros((b_draws + 1, nw))
    c_mat[0] = 1.0
    np.add.at(c_mat, (np.repeat(np.arange(1, b_draws + 1), nw), idx.ravel()), 1.0)
    return c_mat


def _compute_a12() -> dict:
    grid = (8, 11, 16, 23, 32, 64)
    direction = (
        ("revces", ("ces",)),
        ("revdeu", ("deu",)),
        ("revtur", ("tur",)),
        ("fwd18", ("ces", "deu", "tur")),
        ("revpol", ("pol",)),
        ("revukr", ("ukr",)),
    )
    fwd_langs = ("ces", "deu", "tur")
    x_langs = ("ces", "deu", "tur", "pol", "ukr")
    six = ("tinyllama-1.1b", "salamandra-2b", "gemma-2-2b-it", "granite-3.3-2b", "falcon3-3b", "phi-4-mini")
    seed = 11

    rng_d = np.random.default_rng(seed)
    c_mats = {c: _draws_a12(rng_d) for c, _ in direction}
    rng_n = np.random.default_rng(0)
    _draws_a12(rng_n)
    c_mats["ntrex"] = _draws_a12(rng_n)

    def _load_rev_sums(model_dir: str, corpus: str, lang: str):
        w = {}
        for r in store.read_csv_rows(f"{model_dir}/{corpus}_{lang}.csv"):
            w.setdefault(r["scheme"], {})[int(r["window"])] = (float(r["kl_sum"]), float(r["n"]))
        out = {lv: np.array([w[f"u{lv}"][i] for i in range(32)]).T for lv in grid}
        k_sums = [out[lv][0].sum() for lv in grid]
        assert np.isfinite(k_sums).all() and all(np.diff(k_sums) < 0), (model_dir, corpus, lang)
        return out

    def _load_ntrex_sums(model_name: str):
        suffix = "fp32" if model_name == "tinyllama-1.1b" else "legacy32"
        rel = next(
            d for d in (f"cache/support/{model_name}.{suffix}", f"cache/b1/{model_name}.{suffix}")
            if store.exists(f"{d}/windows.csv")
        )
        w = collections.defaultdict(dict)
        for r in store.read_csv_rows(f"{rel}/windows.csv"):
            if r["corpus"] == "ntrex" and r["variant"] == "a" and not r["partner"] and r["scheme"].startswith("u"):
                w[r["lang"], int(r["scheme"][1:])][int(r["window"])] = (float(r["kl"]), float(r["n"]))
        return {k: np.array([v[i] for i in range(32)]).T for k, v in w.items()}

    def _delta_rev(s, e, c_mat, same_text: bool):
        k = lambda d: np.log(np.stack([(c_mat @ d[lv][0]) / (1.0 if same_text else c_mat @ d[lv][1]) for lv in grid], -1))
        return np.clip(core.crossing(np.log2(grid), k(s), k(e)[:, 2])[0] - 4.0, -1.0, 2.0)

    def _delta_ntrex(nt, lang: str, c_mat, same_text: bool):
        lv_ok = [lv for lv in grid if (lang, lv) in nt]
        en = (c_mat @ nt["eng", 16][0]) / (c_mat @ nt["eng", 16][1])
        if same_text:
            en = en * (c_mat @ nt["eng", 16][1]) / (c_mat @ nt[lang, 16][1])
        y = np.log(np.stack([(c_mat @ nt[lang, lv][0]) / (c_mat @ nt[lang, lv][1]) for lv in lv_ok], -1))
        return np.clip(core.crossing(np.log2(lv_ok), y, np.log(en))[0] - 4.0, -1.0, 2.0)

    def _ci_a12(arr):
        b = arr[1:][np.isfinite(arr[1:])]
        lo, hi = np.percentile(b, [2.5, 97.5])
        return dict(point=float(arr[0]), lo=float(lo), hi=float(hi))

    rev_dirs = {}
    for m in six:
        suffix = "fp32" if m == "tinyllama-1.1b" else "legacy32"
        rev_dirs[m] = f"cache/direction_rev/{m}.{suffix}"
    nt_data = {m: _load_ntrex_sums(m) for m in six}

    rev_tok_parts, ntrex_tok_parts = [], []
    raw_rev = {}
    for m in six:
        rt_m, nt_m = [], []
        for c, xs in direction:
            e = _load_rev_sums(rev_dirs[m], c, "eng")
            raw_rev[m, c, "eng"] = e
            for x in xs:
                s = _load_rev_sums(rev_dirs[m], c, x)
                raw_rev[m, c, x] = s
                if c.startswith("rev"):
                    rt_m.append(0.5 * np.log2(s[16][1].sum() / e[16][1].sum()))
        for x in x_langs:
            nt_m.append(0.5 * np.log2(nt_data[m][x, 16][1].sum() / nt_data[m]["eng", 16][1].sum()))
        rev_tok_parts.append(float(np.mean(rt_m)))
        ntrex_tok_parts.append(float(np.mean(nt_m)))

    def _verdict(level, over_half, inside):
        if level["hi"] < 0:
            return "mostly_original" if inside["lo"] > 0 else "no_surcharge"
        if level["lo"] > 0 and over_half["lo"] > 0:
            return "remains"
        if over_half["hi"] < 0:
            return "halved_or_less"
        return "inconclusive"

    def _summarize(rev, ntrex, fwd, rev18):
        n, nd = rev.shape
        pick = np.random.default_rng(seed).integers(0, n, (nd - 1, n))
        f = lambda v: _ci_a12(np.r_[v[:, 0].mean(), v[pick, np.arange(1, nd)[:, None]].mean(-1)])
        o = dict(
            surcharge_when_english_is_the_translation=f(rev),
            surcharge_ntrex=f(ntrex),
            rev_minus_half_of_ntrex=f(rev - ntrex / 2.0),
            rev_minus_ntrex=f(rev - ntrex),
            wmt18_english_original=f(fwd),
            wmt18_english_translated=f(rev18),
            direction_effect_wmt18=f(fwd - rev18),
        )
        o["verdict"] = _verdict(o["surcharge_when_english_is_the_translation"], o["rev_minus_half_of_ntrex"], o["direction_effect_wmt18"])
        return o

    out = {"models": list(six)}
    for name, same_text in (("same_text", True), ("per_token", False)):
        t_map = {k: {} for k in ("rev", "ntrex", "fwd")}
        for m in six:
            for c, xs in direction:
                e = raw_rev[m, c, "eng"]
                kind = "rev" if c.startswith("rev") else "fwd"
                for x in xs:
                    t_map[kind].setdefault(m, {})[x] = _delta_rev(raw_rev[m, c, x], e, c_mats[c], same_text)
            t_map["ntrex"][m] = {x: _delta_ntrex(nt_data[m], x, c_mats["ntrex"], same_text) for x in x_langs}
        m_avg = lambda k, xs: np.stack([np.mean([t_map[k][m][x] for x in xs], 0) for m in six])
        v = _summarize(m_avg("rev", x_langs), m_avg("ntrex", x_langs), m_avg("fwd", fwd_langs), m_avg("rev", fwd_langs))
        v["neg_cells"] = sum(float(t_map["rev"][m][x][0]) < 0.0 for m in six for x in x_langs)
        v["total_cells"] = len(six) * len(x_langs)
        v["without_language"] = {
            x: _summarize(m_avg("rev", [y for y in x_langs if y != x]), m_avg("ntrex", [y for y in x_langs if y != x]), m_avg("fwd", fwd_langs), m_avg("rev", fwd_langs))["verdict"]
            for x in x_langs
        }
        out[name] = v

    rev_tok = float(np.mean(rev_tok_parts))
    ntrex_tok = float(np.mean(ntrex_tok_parts))
    out["token_share"] = dict(
        rev_tokens=rev_tok,
        ntrex_tokens=ntrex_tok,
        rev_share=rev_tok / out["same_text"]["surcharge_when_english_is_the_translation"]["point"],
        ntrex_share=ntrex_tok / out["same_text"]["surcharge_ntrex"]["point"],
    )
    return out
