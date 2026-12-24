"""Section E (siblings cache + weights across 4B/9B/7B, D2, placebo, anchor-free & sensitivity controls)."""
import numpy as np

import local_store as store
import metrics_core as core

LANGS = ("deu", "ces", "pol", "bul", "ukr", "tur", "ell")
LVS = (8, 11, 16, 23, 32, 64)


def _load_support_dir(model_dir: str) -> str:
    for root in ("cache/siblings_9b", "cache/support", "cache/b1"):
        rel = f"{root}/{model_dir}"
        if store.exists(f"{rel}/windows.csv"):
            return rel
    raise FileNotFoundError(f"Missing cache model directory: {model_dir}")


def _load_win_rows(rel_dir: str):
    return store.read_csv_rows(f"{rel_dir}/windows.csv")


def _load_win_map(rows, corpus: str):
    w_map = {}
    for r in rows:
        if r["corpus"] == corpus and r["variant"] == "a" and not r["partner"] and r["scheme"].startswith("u"):
            w_map.setdefault((r["lang"], r["scheme"]), {})[int(r["window"])] = (float(r["n"]), float(r["kl"]))
    return {k: np.array([v[i] for i in range(32)]) for k, v in w_map.items()}


def _load_p2_map(rel_dir: str):
    out = {}
    for r in store.read_csv_rows(f"{rel_dir}/tokens_summary.csv"):
        if r["scheme"] == "u16" and r.get("p2_mean"):
            out[r["corpus"], r["lang"]] = float(r["p2_mean"])
    return out


def _read_wq_siblings(model_name: str, subdir: str = "weights/siblings_sim"):
    a = {}
    for rel in store.list_files(subdir):
        if f"/{model_name}." not in rel or "/ntrexwq_" not in rel:
            continue
        lang = rel.rsplit("_", 1)[1][:-4]
        for r in store.read_csv_rows(rel):
            if r["scheme"].startswith("w"):
                a.setdefault((lang, int(r["scheme"][1:])), {})[int(r["window"])] = (float(r["n"]), float(r["kl_sum"]))
    return {k: np.array([v[i] for i in range(32)]) for k, v in a.items()}


def _ci_w(v):
    return dict(point=float(v[0]), lo=float(np.nanpercentile(v[1:], 2.5)), hi=float(np.nanpercentile(v[1:], 97.5)))


def _d2(models, corpus, p2_noise=None, exclude_bases=(), non_gemma_only=False):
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
    for r in store.read_csv_rows("meta/pairs.csv"):
        also[r["adapted"]] = set(r["other_languages_also_taught"].split())
    taught = lambda repo: {"CS", "BG", "UK"} if "pllum" in repo.lower() else set()
    rows = {}
    for r in store.read_csv_rows("meta/ADAPT_PAIRS.csv"):
        b = next((x for x in (core.norm(r["base_repo"]), core.norm(r["base_open_mirror"] or "-")) if x in models), None)
        q = core.norm(r["adapted_repo"])
        l = r["lang"]
        if r["tier"] != "main" or not b or q not in models:
            continue
        if b in exclude_bases:
            continue
        if non_gemma_only and b.startswith("gemma-"):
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
    per_pair = {core.norm(k): float(v["did"]) for k, v in rows.items()}
    return dict(
        n_pairs=len(r_list),
        did=float(np.mean([r["did"] for r in r_list])),
        lo=a1p[0],
        hi=a1p[1],
        drop=float(np.mean([r["drop"] for r in r_list])),
        drop_lo=a2p[0],
        drop_hi=a2p[1],
        qra_drop=qra,
        per_pair=per_pair,
        verdict=verdict,
    )


def _pair_delta(a_map, b_map, lang_a: str, lang_b: str, ix):
    def _x_map(a):
        lv_ok = [lv for lv in LVS if ("eng", f"u{lv}") in a]
        f = lambda l, lv: np.log(a[l, f"u{lv}"][ix, 1].sum(1) / a[l, f"u{lv}"][ix, 0].sum(1))
        e = f("eng", 16)
        x = {l: core.crossing(np.log2(lv_ok), np.stack([f(l, lv) for lv in lv_ok], 1), e)[0] - 4.0 for l in LANGS}
        k = {l: f(l, 16) for l in ("eng", *LANGS)}
        return x, k

    xa, ka = _x_map(a_map)
    xb, kb = _x_map(b_map)
    d = {l: xb[l] - xa[l] for l in LANGS}
    u, v = d[lang_a], -d[lang_b]
    mean = (u + v) / 2.0
    verdict = (
        "not repeated"
        if np.nanpercentile(mean[1:], 97.5) < 0.12
        else "REPEATED"
        if min(np.nanpercentile(u[1:], 2.5), np.nanpercentile(v[1:], 2.5)) > 0
        else "undetermined"
    )
    return dict(d=d, first=u, second=v, mean=mean, verdict=verdict, ka=ka, kb=kb)


def _anchor_free(a_u16: dict, b_u16: dict, la: str, lb: str, ix):
    def k(w):
        return {l: (lambda t: np.log2(t[ix, 1].sum(1) / t[ix, 0].sum(1)) / 2.0)(np.array([v[i] for i in range(32)])) for l, v in w.items() if len(v) == 32}

    aa, bb = k(a_u16), k(b_u16)
    x = bb[la] - aa[la]
    y = aa[lb] - bb[lb]
    return dict(first=_ci_w(x), second=_ci_w(y), mean=_ci_w((x + y) / 2.0))


def _u16_from_rows(rows, corpus: str):
    out = {}
    for r in rows:
        if (r["corpus"], r["variant"], r["scheme"]) == (corpus, "a", "u16") and not r["partner"]:
            out.setdefault(r["lang"], {})[int(r["window"])] = (float(r["n"]), float(r["kl"]))
    return out


def _w16_from_wq(model_name: str, subdir: str = "weights/siblings_sim"):
    out = {}
    for rel in store.list_files(subdir):
        if f"/{model_name}." in rel and "/ntrexwq_" in rel:
            lang = rel.rsplit("_", 1)[1][:-4]
            for r in store.read_csv_rows(rel):
                if r["scheme"] == "w16":
                    out.setdefault(lang, {})[int(r["window"])] = (float(r["n"]), float(r["kl_sum"]))
    return out


def _norm_lv_map(t_map: dict) -> dict:
    out = {}
    for (lang, lv), arr in t_map.items():
        if isinstance(lv, str) and lv.startswith("u") and lv[1:].isdigit():
            out[lang, int(lv[1:])] = arr
        elif isinstance(lv, int):
            out[lang, lv] = arr
    return out


def _who_pays_row(base_t: dict, a_t: dict, b_t: dict, la: str, lb: str, ix) -> dict:
    bt, at, zt = _norm_lv_map(base_t), _norm_lv_map(a_t), _norm_lv_map(b_t)

    def _raw(t):
        return {
            l: np.log(t[l, 16][ix, 1].sum(1) / t[l, 16][ix, 0].sum(1)) / np.log(4.0)
            for l in ("eng", *LANGS)
            if (l, 16) in t and np.isfinite(t[l, 16]).all()
        }

    def _anchored(t):
        f = lambda l, lv: np.log(t[l, lv][ix, 1].sum(1) / t[l, lv][ix, 0].sum(1))
        return {
            l: core.crossing(np.log2(LVS), np.stack([f(l, lv) for lv in LVS], 1), f("eng", 16))[0] - 4.0
            for l in LANGS
            if all((l, lv) in t and np.isfinite(t[l, lv]).all() for lv in LVS)
        }

    out = {}
    for measure, fn in (("raw", _raw), ("anchored", _anchored)):
        x, y, z = fn(bt), fn(at), fn(zt)
        own = -((y[la] - x[la]) + (z[lb] - x[lb])) / 2.0
        oth = ((z[la] - x[la]) + (y[lb] - x[lb])) / 2.0
        eff = own + oth
        share = own / eff
        out[measure] = dict(
            own_fall=_ci_w(own),
            sibling_rise=_ci_w(oth),
            effect=_ci_w(eff),
            own_share=_ci_w(share),
        )
    return out


def run(models, p2_noise) -> dict:
    res = {}
    rng = np.random.default_rng(0)
    ix = np.vstack([np.arange(32), rng.integers(0, 32, (10000, 32))])

    # Load raw rows for all three sibling pairs and their bases.
    dirs = {
        m: _load_support_dir(f"{m}.legacy32")
        for m in ("mamaylm-9b", "bggpt-9b", "gemma-2-9b-it", "mamaylm-4b", "bggpt-4b", "bielik-7b", "leolm-7b", "mistral-7b")
    }
    raw = {m: _load_win_rows(d) for m, d in dirs.items()}
    p2_dir = {m: _load_p2_map(d) for m, d in dirs.items()}

    # E1 & E2: 9B siblings cache (NTREX & WMT24++)
    for tag, corpus in (("E1", "ntrex"), ("E2", "wmt24pp")):
        a_map = _load_win_map(raw["mamaylm-9b"], corpus)
        b_map = _load_win_map(raw["bggpt-9b"], corpus)
        g_map = _load_win_map(raw["gemma-2-9b-it"], corpus)
        p9 = _pair_delta(a_map, b_map, "ukr", "bul", ix)
        res[tag] = dict(mean=_ci_w(p9["mean"]), uk=_ci_w(p9["first"]), bg=_ci_w(p9["second"]))
        fg = lambda l: np.log(g_map[l, "u16"][:, 1].sum() / g_map[l, "u16"][:, 0].sum())
        own = (p9["ka"]["ukr"][0] - fg("ukr")) + (p9["kb"]["bul"][0] - fg("bul"))
        oth = (p9["ka"]["bul"][0] - fg("bul")) + (p9["kb"]["ukr"][0] - fg("ukr"))
        if tag == "E1":
            e5_ntrex = float(-own / (oth - own))
        else:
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
            a = _load_win_map(_load_win_rows(f"cache/siblings_9b/{m_name}{suffix}"), "ntrex")
            f = lambda l, lv: np.log(a[l, f"u{lv}"][:, 1].sum() / a[l, f"u{lv}"][:, 0].sum())
            lv_ok = [lv for lv in LVS if ("eng", f"u{lv}") in a]
            return {l: float(core.crossing(np.log2(lv_ok), np.array([[f(l, lv) for lv in lv_ok]]), np.array([f("eng", 16)]))[0][0]) - 4.0 for l in ("ukr", "bul")}
        da, db = _pt("mamaylm-9b"), _pt("bggpt-9b")
        rot_vals[suffix.lstrip(".")] = float(((db["ukr"] - da["ukr"]) + (da["bul"] - db["bul"])) / 2.0)
    res["E4"] = rot_vals

    # E6: 4B vs PT base ln KL own vs others
    base_pt = key("gemma-3-4b-pt")
    f_lkl = lambda m, l: float(core.lkl(models[m], "ntrex", l, 16, core.ONE)[0])
    uk_d = {l: f_lkl(m4a, l) - f_lkl(base_pt, l) for l in LANGS}
    bg_d = {l: f_lkl(m4b, l) - f_lkl(base_pt, l) for l in LANGS}
    res["E6"] = dict(
        uk_own=uk_d["ukr"],
        uk_others=float(np.mean([v for l, v in uk_d.items() if l != "ukr"])),
        bg_own=bg_d["bul"],
        bg_others=float(np.mean([v for l, v in bg_d.items() if l != "bul"])),
    )

    # E7, E8, E9: D2 (9/8 pairs updated + non-Gemma 4 pairs + legacy 7/6 pairs) and without output sensitivity
    e7_nt = _d2(models, "ntrex")
    e7_wm = _d2(models, "wmt24pp")
    e7_leg_nt = _d2(models, "ntrex", exclude_bases=("mistral-7b-v0.1",))
    e7_leg_wm = _d2(models, "wmt24pp", exclude_bases=("mistral-7b-v0.1",))
    e7_ng_nt = _d2(models, "ntrex", non_gemma_only=True)
    res["E7"] = dict(ntrex=e7_nt, wmt24pp=e7_wm, non_gemma_ntrex=e7_ng_nt, legacy_ntrex=e7_leg_nt, legacy_wmt24pp=e7_leg_wm)
    res["E8"] = dict(
        ntrex=_d2(models, "ntrex", p2_noise),
        wmt24pp=_d2(models, "wmt24pp", p2_noise),
        legacy_ntrex=_d2(models, "ntrex", p2_noise, exclude_bases=("mistral-7b-v0.1",)),
        legacy_wmt24pp=_d2(models, "wmt24pp", p2_noise, exclude_bases=("mistral-7b-v0.1",)),
    )
    res["E9"] = dict(ntrex=e7_nt["qra_drop"], wmt24pp=e7_wm["qra_drop"])

    # E10, E11, E12: siblings under simulated weights (NTREX)
    for tag, size, base in (("E10", "9b", "gemma-2-9b-it"), ("E11", "4b", "gemma-3-4b-it")):
        t_map = {m: _read_wq_siblings(m) for m in (f"mamaylm-{size}", f"bggpt-{size}", base)}
        x_map, k_map = {}, {}
        for m, a in t_map.items():
            f = lambda l, lv: np.log(a[l, lv][ix, 1].sum(1) / a[l, lv][ix, 0].sum(1))
            for l in sorted({l for l, _ in a}):
                k_map[m, l] = f(l, 16)[0]
                if l != "eng":
                    x_map[m, l] = core.crossing(np.log2(LVS), np.stack([f(l, lv) for lv in LVS], 1), f("eng", 16))[0] - 4.0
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

    # E13, E14, E15, E15a, E15b: 7B siblings cache (Bielik-7B PL vs LeoLM-7B DE, base Mistral-7B)
    e13, e14, e15a, e15b = {}, {}, {}, {}
    unt = ("ukr", "bul", "ell", "ces", "tur")
    for corpus in ("ntrex", "wmt24pp"):
        ap = _load_win_map(raw["bielik-7b"], corpus)
        bp = _load_win_map(raw["leolm-7b"], corpus)
        bm = _load_win_map(raw["mistral-7b"], corpus)
        p7 = _pair_delta(ap, bp, "pol", "deu", ix)
        e13[corpus] = dict(mean=_ci_w(p7["mean"]), pl=_ci_w(p7["first"]), de=_ci_w(p7["second"]), verdict=p7["verdict"])

        # E14: decomposition vs Mistral-7B in half log2 KL at 16 levels
        f_base = lambda l: np.log(bm[l, "u16"][ix, 1].sum(1) / bm[l, "u16"][ix, 0].sum(1))
        kb = {l: f_base(l) / np.log(4.0) for l in ("eng", *LANGS)}
        kp = {l: p7["ka"][l] / np.log(4.0) for l in ("eng", *LANGS)}
        kg = {l: p7["kb"][l] / np.log(4.0) for l in ("eng", *LANGS)}
        own = -((kp["pol"] - kb["pol"]) + (kg["deu"] - kb["deu"])) / 2.0
        oth = ((kg["pol"] - kb["pol"]) + (kp["deu"] - kb["deu"])) / 2.0
        e14[corpus] = dict(taught_fall=_ci_w(own), sibling_rise=_ci_w(oth), own_share=float(own[0] / (own[0] + oth[0])))

        # E15: untaught languages + DE beyond UK (NTREX)
        if corpus == "ntrex":
            res["E15"] = dict(
                untaught={l: float(p7["d"][l][0]) for l in unt},
                de_beyond_uk=_ci_w(p7["d"]["ukr"] - p7["d"]["deu"]),
            )

        # E15a: placebo over all 10 unordered pairs of untaught languages
        p_vals = [abs(float(p7["d"][x][0] - p7["d"][y][0])) / 2.0 for i, x in enumerate(unt) for y in unt[i + 1 :]]
        e15a[corpus] = dict(n_pairs=len(p_vals), max_abs=float(max(p_vals)), mean_abs=float(np.mean(p_vals)), above_all=bool(p7["mean"][0] > max(p_vals)))

        # E15b: vs Mistral-7B base in ln KL (16 levels)
        kb_ln = {l: f_base(l)[0] for l in ("eng", *LANGS)}
        bielik_d = {l: float(p7["ka"][l][0] - kb_ln[l]) for l in ("eng", *LANGS)}
        leolm_d = {l: float(p7["kb"][l][0] - kb_ln[l]) for l in ("eng", *LANGS)}
        e15b[corpus] = dict(
            bielik_pl=bielik_d["pol"],
            bielik_others_pos=sum(v > 0 for l, v in bielik_d.items() if l != "pol"),
            leolm_de=leolm_d["deu"],
            leolm_others_pos=sum(v > 0 for l, v in leolm_d.items() if l != "deu"),
        )
    res["E13"] = e13
    res["E14"] = e14
    res["E15a"] = e15a
    res["E15b"] = e15b

    # E15c: anchor-free siblings (half log2 KL per token at 16 levels)
    e15c = {}
    for corpus in ("ntrex", "wmt24pp"):
        e15c[f"cache_4b_{corpus}"] = _anchor_free(_u16_from_rows(raw["mamaylm-4b"], corpus), _u16_from_rows(raw["bggpt-4b"], corpus), "ukr", "bul", ix)
        e15c[f"cache_9b_{corpus}"] = _anchor_free(_u16_from_rows(raw["mamaylm-9b"], corpus), _u16_from_rows(raw["bggpt-9b"], corpus), "ukr", "bul", ix)
        e15c[f"cache_7b_{corpus}"] = _anchor_free(_u16_from_rows(raw["bielik-7b"], corpus), _u16_from_rows(raw["leolm-7b"], corpus), "pol", "deu", ix)
    for size in ("4b", "9b"):
        e15c[f"weights_{size}_ntrex"] = _anchor_free(_w16_from_wq(f"mamaylm-{size}"), _w16_from_wq(f"bggpt-{size}"), "ukr", "bul", ix)
    w7_a, w7_b = _w16_from_wq("bielik-7b"), _w16_from_wq("leolm-7b")
    if w7_a and w7_b:
        e15c["weights_7b_ntrex"] = _anchor_free(w7_a, w7_b, "pol", "deu", ix)
    res["E15c"] = e15c

    # E15d: output-sensitivity-adjusted sibling effect across 4B, 9B, 7B
    e15d = {}
    sib_pairs = (("4b", "mamaylm-4b", "bggpt-4b", "ukr", "bul"), ("9b", "mamaylm-9b", "bggpt-9b", "ukr", "bul"), ("7b", "bielik-7b", "leolm-7b", "pol", "deu"))
    for tag, ma, mb, la, lb in sib_pairs:
        for corpus in ("ntrex", "wmt24pp"):
            p_res = _pair_delta(_load_win_map(raw[ma], corpus), _load_win_map(raw[mb], corpus), la, lb, ix)
            nz = lambda p, l: 0.5 * np.log2((1.0 - p[corpus, l]) / (1.0 - p[corpus, "eng"]))
            n_la = nz(p2_dir[mb], la) - nz(p2_dir[ma], la)
            n_lb = nz(p2_dir[mb], lb) - nz(p2_dir[ma], lb)
            sens_part = (n_la - n_lb) / 2.0
            e15d[f"{tag}_{corpus}"] = dict(
                as_is=_ci_w(p_res["mean"]),
                sensitivity_part=float(sens_part),
                after=_ci_w(p_res["mean"] - sens_part),
            )
    res["E15d"] = e15d

    # E16 & E17: 7B sibling simulated weights (Bielik-7B PL vs LeoLM-7B DE, NTREX) and untaught Ukrainian control
    t7_a, t7_b = _read_wq_siblings("bielik-7b"), _read_wq_siblings("leolm-7b")
    if t7_a and t7_b:
        t_map = {"bielik-7b": t7_a, "leolm-7b": t7_b}
        x_map = {}
        for m, a in t_map.items():
            f = lambda l, lv: np.log(a[l, lv][ix, 1].sum(1) / a[l, lv][ix, 0].sum(1))
            for l in sorted({l for l, _ in a}):
                if l != "eng":
                    x_map[m, l] = core.crossing(np.log2(LVS), np.stack([f(l, lv) for lv in LVS], 1), f("eng", 16))[0] - 4.0
        u = x_map["leolm-7b", "pol"] - x_map["bielik-7b", "pol"]
        v = x_map["bielik-7b", "deu"] - x_map["leolm-7b", "deu"]
        mean = (u + v) / 2.0
        verdict = "not repeated" if np.nanpercentile(mean[1:], 97.5) < 0.12 else "REPEATED" if min(np.nanpercentile(u[1:], 2.5), np.nanpercentile(v[1:], 2.5)) > 0 else "undetermined"

        # Windows 23..31 (no Polish NBSP, description only)
        idx23 = np.arange(23, 32)
        f23 = lambda a, l, lv: np.log(a[l, lv][idx23, 1].sum() / a[l, lv][idx23, 0].sum())
        x23 = {
            m: {
                l: float(core.crossing(np.log2(LVS), np.array([[f23(a, l, lv) for lv in LVS]]), np.array([f23(a, "eng", 16)]))[0][0]) - 4.0
                for l in ("pol", "deu")
            }
            for m, a in t_map.items()
        }
        w23_mean = ((x23["leolm-7b"]["pol"] - x23["bielik-7b"]["pol"]) + (x23["bielik-7b"]["deu"] - x23["leolm-7b"]["deu"])) / 2.0
        res["E16"] = dict(mean=_ci_w(mean), pl=_ci_w(u), de=_ci_w(v), verdict=verdict, windows_23_31_mean=float(w23_mean))

        d_ukr = x_map["leolm-7b", "ukr"] - x_map["bielik-7b", "ukr"]
        de_beyond_uk = d_ukr - (x_map["leolm-7b", "deu"] - x_map["bielik-7b", "deu"])
        e17 = dict(ukr_leolm_minus_bielik=_ci_w(d_ukr), de_beyond_uk=_ci_w(de_beyond_uk))
        unt7 = ("ukr", "ces", "tur")
        if all(("bielik-7b", l) in x_map and ("leolm-7b", l) in x_map for l in unt7):
            d_b = {l: x_map["bielik-7b", l] - x_map["leolm-7b", l] for l in ("pol", "deu", *unt7)}
            eff = ((-d_b["pol"]) + d_b["deu"]) / 2.0
            max_c = np.max(
                [np.abs(d_b[x] - d_b[y]) / 2.0 for i, x in enumerate(unt7) for y in unt7[i + 1 :]],
                axis=0,
            )
            sd_u = np.std(np.stack([d_b[u] for u in unt7], axis=0), axis=0, ddof=1)
            subsets = {
                "all": unt7,
                "without_ukr": ("ces", "tur"),
                "without_ces": ("ukr", "tur"),
                "without_tur": ("ukr", "ces"),
                "only_ukr": ("ukr",),
                "only_ces": ("ces",),
                "only_tur": ("tur",),
            }
            de_net = {name: _ci_w(d_b["deu"] - sum(d_b[u] for u in s) / len(s)) for name, s in subsets.items()}
            pl_net = {name: _ci_w(-d_b["pol"] + sum(d_b[u] for u in s) / len(s)) for name, s in subsets.items()}
            verdict_fn = lambda c: "consistent" if c["lo"] > 0 else ("contradicts" if c["hi"] < 0 else "undetermined")
            e17.update(
                dearer_in_bielik={l: _ci_w(d_b[l]) for l in ("pol", "deu", *unt7)},
                effect=_ci_w(eff),
                largest_untaught_contrast=_ci_w(max_c),
                effect_minus_largest=_ci_w(eff - max_c),
                untaught_sd=_ci_w(sd_u),
                de_net=de_net,
                pl_net=pl_net,
                verdict_de=verdict_fn(de_net["all"]),
                verdict_pl=verdict_fn(pl_net["all"]),
            )
        res["E17"] = e17

    # E18: Who Pays decomposition in BOTH measures (raw half-log2 KL vs English-anchored surcharge)
    e18 = {}
    for corpus in ("ntrex", "wmt24pp"):
        e18[f"cache_9b_{corpus}"] = _who_pays_row(
            _load_win_map(raw["gemma-2-9b-it"], corpus),
            _load_win_map(raw["mamaylm-9b"], corpus),
            _load_win_map(raw["bggpt-9b"], corpus),
            "ukr",
            "bul",
            ix,
        )
        e18[f"cache_7b_{corpus}"] = _who_pays_row(
            _load_win_map(raw["mistral-7b"], corpus),
            _load_win_map(raw["bielik-7b"], corpus),
            _load_win_map(raw["leolm-7b"], corpus),
            "pol",
            "deu",
            ix,
        )
    w9_base = _read_wq_siblings("gemma-2-9b-it")
    w9_a = _read_wq_siblings("mamaylm-9b")
    w9_b = _read_wq_siblings("bggpt-9b")
    if w9_base and w9_a and w9_b:
        e18["weights_9b_ntrex"] = _who_pays_row(w9_base, w9_a, w9_b, "ukr", "bul", ix)
    w7_base = _read_wq_siblings("mistral-7b")
    if w7_base and t7_a and t7_b:
        e18["weights_7b_ntrex"] = _who_pays_row(w7_base, t7_a, t7_b, "pol", "deu", ix)
    res["E18"] = e18

    # E19: Untaught Ukrainian vs Mistral-7B base in half log2 KL at 16 levels
    e19 = {}
    c7_base_nt = _norm_lv_map(_load_win_map(raw["mistral-7b"], "ntrex"))
    c7_a_nt = _norm_lv_map(_load_win_map(raw["bielik-7b"], "ntrex"))
    c7_b_nt = _norm_lv_map(_load_win_map(raw["leolm-7b"], "ntrex"))
    _r16 = lambda t, l: float(np.log(t[l, 16][:, 1].sum() / t[l, 16][:, 0].sum()) / np.log(4.0))
    e19["cache_ntrex_bielik_ukr"] = _r16(c7_a_nt, "ukr") - _r16(c7_base_nt, "ukr")
    e19["cache_ntrex_leolm_ukr"] = _r16(c7_b_nt, "ukr") - _r16(c7_base_nt, "ukr")
    if w7_base and t7_a and t7_b and ("ukr", 16) in w7_base and ("ukr", 16) in t7_a and ("ukr", 16) in t7_b:
        e19["weights_bielik_ukr"] = _r16(t7_a, "ukr") - _r16(w7_base, "ukr")
        e19["weights_leolm_ukr"] = _r16(t7_b, "ukr") - _r16(w7_base, "ukr")
    res["E19"] = e19
    return res
