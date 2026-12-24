"""Section E (siblings cache + weights, D2 difference-of-differences, noise check, rotations)."""
import numpy as np

import local_store as store
import metrics_core as core


def _load_9b_rows(model_dir: str):
    return store.read_csv_rows(f"big/data_9b/{model_dir}/windows.csv")


def _load_9b_map(rows, corpus):
    w_map = {}
    for r in rows:
        if r["corpus"] == corpus and r["variant"] == "a" and not r["partner"] and r["scheme"].startswith("u"):
            w_map.setdefault((r["lang"], r["scheme"]), {})[int(r["window"])] = (float(r["n"]), float(r["kl"]))
    return {k: np.array([v[i] for i in range(32)]) for k, v in w_map.items()}


def _load_9b_nll(model_dir: str):
    out = {}
    for r in store.read_csv_rows(f"big/data_9b/{model_dir}/tokens_summary.csv"):
        if r["corpus"] == "ntrex":
            out[r["lang"]] = float(r["nll_fp"])
    return out


def _read_wq_siblings(model_name: str):
    a = {}
    for rel in store.list_files("bits_support/wq_siblings"):
        if f"/{model_name}." not in rel or "/ntrexwq_" not in rel:
            continue
        lang = rel.rsplit("_", 1)[1][:-4]
        for r in store.read_csv_rows(rel):
            if r["scheme"].startswith("w"):
                a.setdefault((lang, int(r["scheme"][1:])), {})[int(r["window"])] = (float(r["n"]), float(r["kl_sum"]))
    return {k: np.array([v[i] for i in range(32)]) for k, v in a.items()}


def _ci_w(v):
    return dict(point=float(v[0]), lo=float(np.nanpercentile(v[1:], 2.5)), hi=float(np.nanpercentile(v[1:], 97.5)))


def _d2(models, corpus, p2_noise=None):
    k_list = list(core.LANGS)
    rng = np.random.default_rng(0)
    one = core.ONE
    w_draw = np.stack([np.bincount(r, minlength=32) for r in rng.integers(0, 32, (10000, 32))]).astype(float)
    p_map, b_map = {}, {}
    for m in models:
        for l in k_list:
            g = core.LANGS[l]
            p = core.delta_bits(models[m], corpus, g, one)
            if p is not None:
                p_val = float(p[0])
                b_val = core.delta_bits(models[m], corpus, g, w_draw)
                if p2_noise is not None:
                    if (m, corpus, g) not in p2_noise or (m, corpus, "eng") not in p2_noise:
                        continue
                    ns = 0.5 * np.log2((1.0 - p2_noise[m, corpus, g]) / (1.0 - p2_noise[m, corpus, "eng"]))
                    p_val = p_val - ns
                    b_val = b_val - ns
                p_map[m, corpus, l] = p_val
                b_map[m, corpus, l] = b_val
    also = {}
    for r in store.read_csv_rows("bits_support/pairs.csv"):
        also[r["adapted"]] = set(r["other_languages_also_taught"].split())
    taught = lambda repo: {"CS", "BG", "UK"} if "pllum" in repo.lower() else set()
    rows = {}
    for r in store.read_csv_rows("bits_support/ADAPT_PAIRS.csv"):
        b = next((x for x in (core.norm(r["base_repo"]), core.norm(r["base_open_mirror"] or "-")) if x in models), None)
        q = core.norm(r["adapted_repo"])
        l = r["lang"]
        if r["tier"] != "main" or not b or q not in models:
            continue
        others = [k for k in k_list if k != l and k not in taught(r["adapted_repo"]) and (b, corpus, k) in p_map and (q, corpus, k) in p_map]
        if not others or (b, corpus, l) not in p_map or (q, corpus, l) not in p_map:
            continue
        ch = lambda k, s: s[b, corpus, k] - s[q, corpus, k]
        x = ch(l, p_map)
        y = sum(ch(k, p_map) for k in others) / len(others)
        xb = ch(l, b_map)
        yb = sum(ch(k, b_map) for k in others) / len(others)
        rows[r["adapted_repo"]] = dict(drop=float(x), did=float(x - y), _xb=xb, _yb=yb)
    r_list = list(rows.values())
    x_arr = np.stack([r["_xb"] for r in r_list])
    y_arr = x_arr - np.stack([r["_yb"] for r in r_list])
    u = np.stack([np.bincount(z, minlength=len(r_list)) for z in rng.integers(0, len(r_list), (10000, len(r_list)))]).astype(float).T
    pb = lambda v: [float(z) for z in np.nanpercentile((u * v).sum(0) / len(r_list), [2.5, 97.5])]
    a1p, a2p = pb(y_arr), pb(x_arr)
    pos = float(np.mean([r["did"] > 0 for r in r_list]))
    ok = len(r_list) >= 5
    verdict = ("" if ok else "interim: ") + ("refuted" if a1p[1] < 0 else "confirmed" if a1p[0] > 0 and pos >= 0.75 and a2p[0] > 0 else "inconclusive")
    qra = next((v["drop"] for k, v in rows.items() if "qra-1b" in k.lower()), None)
    return dict(n_pairs=len(r_list), did=float(np.mean([r["did"] for r in r_list])), lo=a1p[0], hi=a1p[1], drop=float(np.mean([r["drop"] for r in r_list])), qra_drop=qra, verdict=verdict)


def run(models, p2_noise) -> dict:
    res = {}
    langs = ("deu", "ces", "pol", "bul", "ukr", "tur", "ell")
    lvs = (8, 11, 16, 23, 32, 64)
    rng = np.random.default_rng(0)
    ix = np.vstack([np.arange(32), rng.integers(0, 32, (10000, 32))])

    # E1 & E2: 9B siblings cache (NTREX & WMT24++)
    raw9 = {m: _load_9b_rows(f"{m}.legacy32") for m in ("mamaylm-9b", "bggpt-9b", "gemma-2-9b-it")}
    for tag, corpus in (("E1", "ntrex"), ("E2", "wmt24pp")):
        x_map, k_map = {}, {}
        for m, rows in raw9.items():
            a = _load_9b_map(rows, corpus)
            lv_ok = [lv for lv in lvs if ("eng", f"u{lv}") in a]
            f = lambda l, lv: np.log(a[l, f"u{lv}"][ix, 1].sum(1) / a[l, f"u{lv}"][ix, 0].sum(1))
            e = f("eng", 16)
            for l in langs:
                x_map[m, l] = core.crossing(np.log2(lv_ok), np.stack([f(l, lv) for lv in lv_ok], 1), e)[0] - 4.0
            for l in ("eng", *langs):
                k_map[m, l] = f(l, 16)[0]
        u = x_map["bggpt-9b", "ukr"] - x_map["mamaylm-9b", "ukr"]
        b = x_map["mamaylm-9b", "bul"] - x_map["bggpt-9b", "bul"]
        res[tag] = dict(mean=_ci_w((u + b) / 2.0), uk=_ci_w(u), bg=_ci_w(b))
        if tag == "E1":
            # E5: 9B own-fall share in ln KL (NTREX & WMT24++ computed below too)
            own = (k_map["mamaylm-9b", "ukr"] - k_map["gemma-2-9b-it", "ukr"]) + (k_map["bggpt-9b", "bul"] - k_map["gemma-2-9b-it", "bul"])
            oth = (k_map["mamaylm-9b", "bul"] - k_map["gemma-2-9b-it", "bul"]) + (k_map["bggpt-9b", "ukr"] - k_map["gemma-2-9b-it", "ukr"])
            e5_ntrex = float(-own / (oth - own))
        else:
            own = (k_map["mamaylm-9b", "ukr"] - k_map["gemma-2-9b-it", "ukr"]) + (k_map["bggpt-9b", "bul"] - k_map["gemma-2-9b-it", "bul"])
            oth = (k_map["mamaylm-9b", "bul"] - k_map["gemma-2-9b-it", "bul"]) + (k_map["bggpt-9b", "ukr"] - k_map["gemma-2-9b-it", "ukr"])
            e5_wmt = float(-own / (oth - own))
    res["E5"] = dict(ntrex_share_lnkl=e5_ntrex, wmt24pp_share_lnkl=e5_wmt)

    # E3: 4B siblings cache
    key = lambda s: next(m for m in models if s in m.lower())
    m4a = key("mamaylm-gemma-3-4b")
    m4b = key("bggpt-gemma-3-4b")
    w4 = np.stack([np.bincount(r, minlength=32) for r in np.random.default_rng(0).integers(0, 32, (10000, 32))]).astype(float)
    e3 = {}
    for corpus in ("ntrex", "wmt24pp"):
        uk = core.delta_bits(models[m4b], corpus, "ukr", w4) - core.delta_bits(models[m4a], corpus, "ukr", w4)
        bg = core.delta_bits(models[m4a], corpus, "bul", w4) - core.delta_bits(models[m4b], corpus, "bul", w4)
        uk_p = float(core.delta_bits(models[m4b], corpus, "ukr", core.ONE)[0] - core.delta_bits(models[m4a], corpus, "ukr", core.ONE)[0])
        bg_p = float(core.delta_bits(models[m4a], corpus, "bul", core.ONE)[0] - core.delta_bits(models[m4b], corpus, "bul", core.ONE)[0])
        mean_w = (uk + bg) / 2.0
        e3[corpus] = dict(point=(uk_p + bg_p) / 2.0, lo=float(np.percentile(mean_w, 2.5)), hi=float(np.percentile(mean_w, 97.5)))
    res["E3"] = e3

    # E4: 9B three rotations
    rot_vals = {}
    for suffix in (".legacy32", ".legacy32.rotpre1", ".legacy32.rotpre2"):
        def _pt(m_name):
            a = _load_9b_map(_load_9b_rows(f"{m_name}{suffix}"), "ntrex")
            f = lambda l, lv: np.log(a[l, f"u{lv}"][:, 1].sum() / a[l, f"u{lv}"][:, 0].sum())
            lv_ok = [lv for lv in lvs if ("eng", f"u{lv}") in a]
            return {l: float(core.crossing(np.log2(lv_ok), np.array([[f(l, lv) for lv in lv_ok]]), np.array([f("eng", 16)]))[0][0]) - 4.0 for l in ("ukr", "bul")}
        da, db = _pt("mamaylm-9b"), _pt("bggpt-9b")
        rot_vals[suffix.lstrip(".")] = float(((db["ukr"] - da["ukr"]) + (da["bul"] - db["bul"])) / 2.0)
    res["E4"] = rot_vals

    # E6: 4B vs PT base ln KL own vs others
    base_pt = key("gemma-3-4b-pt")
    f_lkl = lambda m, l: float(core.lkl(models[m], "ntrex", l, 16, core.ONE)[0])
    uk_d = {l: f_lkl(m4a, l) - f_lkl(base_pt, l) for l in langs}
    bg_d = {l: f_lkl(m4b, l) - f_lkl(base_pt, l) for l in langs}
    res["E6"] = dict(
        uk_own=uk_d["ukr"],
        uk_others=float(np.mean([v for l, v in uk_d.items() if l != "ukr"])),
        bg_own=bg_d["bul"],
        bg_others=float(np.mean([v for l, v in bg_d.items() if l != "bul"])),
    )

    # E7, E8, E9: D2 and D2 without output sensitivity + Qra-1b drop
    res["E7"] = dict(ntrex=_d2(models, "ntrex"), wmt24pp=_d2(models, "wmt24pp"))
    res["E8"] = dict(ntrex=_d2(models, "ntrex", p2_noise), wmt24pp=_d2(models, "wmt24pp", p2_noise))
    res["E9"] = dict(ntrex=res["E7"]["ntrex"]["qra_drop"], wmt24pp=res["E7"]["wmt24pp"]["qra_drop"])

    # E10, E11, E12: siblings under simulated weights (NTREX)
    for tag, size, base in (("E10", "9b", "gemma-2-9b-it"), ("E11", "4b", "gemma-3-4b-it")):
        t_map = {m: _read_wq_siblings(m) for m in (f"mamaylm-{size}", f"bggpt-{size}", base)}
        x_map, k_map = {}, {}
        for m, a in t_map.items():
            f = lambda l, lv: np.log(a[l, lv][ix, 1].sum(1) / a[l, lv][ix, 0].sum(1))
            for l in sorted({l for l, _ in a}):
                k_map[m, l] = f(l, 16)[0]
                if l != "eng":
                    x_map[m, l] = core.crossing(np.log2(lvs), np.stack([f(l, lv) for lv in lvs], 1), f("eng", 16))[0] - 4.0
        ma, bg = f"mamaylm-{size}", f"bggpt-{size}"
        u = x_map[bg, "ukr"] - x_map[ma, "ukr"]
        b = x_map[ma, "bul"] - x_map[bg, "bul"]
        mean = (u + b) / 2.0
        verdict = "not repeated" if np.nanpercentile(mean[1:], 97.5) < 0.12 else "REPEATED" if min(np.nanpercentile(u[1:], 2.5), np.nanpercentile(b[1:], 2.5)) > 0 else "undetermined"
        res[tag] = dict(mean=_ci_w(mean), uk=_ci_w(u), bg=_ci_w(b), verdict=verdict)
        if tag == "E10":
            c = lambda m, l: k_map[m, l] - k_map[base, l]
            own = c(ma, "ukr") + c(bg, "bul")
            oth = c(ma, "bul") + c(bg, "ukr")
            res["E12"] = dict(share_own_lnkl=float(-own / (oth - own)))
    return res
