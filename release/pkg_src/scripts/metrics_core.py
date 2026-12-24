"""Shared statistical helpers for offline reproduction (zero git, zero network)."""
import collections
import numpy as np
import local_store as store

LANGS = dict(DE="deu", CS="ces", PL="pol", BG="bul", UK="ukr", TR="tur", EL="ell")
K = list(LANGS)
GRID_FLORES = (3, 4, 5, 6, 8, 11, 16, 23, 32, 64, 256)
GRID_NTREX = (8, 11, 16, 23, 32)
ONE = np.ones((1, 32))
SUPPORT_DIRS = ("cache/support", "cache/b1")


def norm(repo: str) -> str:
    return repo.split("/")[-1].lower().replace("meta-", "")


def crossing(x, y, target):
    """Largest b where curve y crosses target; x ascending (P,), y (R, P), target (R,)."""
    y = np.atleast_2d(y)
    r_count, p_count = y.shape
    b = np.full(r_count, np.nan)
    ext = np.zeros(r_count, bool)
    todo = np.ones(r_count, bool)
    for i in range(p_count - 2, -1, -1):
        lo, hi = y[:, i] - target, y[:, i + 1] - target
        hit = todo & (lo * hi <= 0) & (lo != hi)
        b[hit] = x[i] + (x[i + 1] - x[i]) * lo[hit] / (lo[hit] - hi[hit])
        todo &= ~hit
    for r in np.flatnonzero(todo):
        i = p_count - 2 if (y[r] > target[r]).all() else 0
        s = (y[r, i + 1] - y[r, i]) / (x[i + 1] - x[i])
        v = x[i] + (target[r] - y[r, i]) / s if s else np.nan
        ext[r] = True
        b[r] = v if x[0] - 1 <= v <= x[-1] + 1 else np.nan
    return b, ext


def iter_pool_extra_rows():
    """Yield (repo, family, corpus, lang, rows) from bundled cache/pool_extra CSVs."""
    for rel in store.list_files("cache/pool_extra"):
        d, fn = rel.rsplit("/", 1)
        if not fn.endswith(".csv") or fn.count("_") != 1 or ".rot" in d:
            continue
        meta = store.read_json(f"{d}/meta.json")
        yield meta["repo"], meta["family"], *fn[:-4].split("_"), store.read_csv_rows(rel)


def load_support_models():
    """Load cache simulator window sums (variant a, rotation 0) across support pools."""
    out = {}
    for repo, fam, c, l, rows in iter_pool_extra_rows():
        t_map = {}
        for r in rows:
            if r["scheme"].startswith("u"):
                t_map.setdefault(int(r["scheme"][1:]), {})[int(r["window"])] = (
                    float(r["n"]),
                    float(r["kl_sum"]),
                )
        for lv, v in t_map.items():
            if len(v) == 32:
                out.setdefault(norm(repo), dict(family=fam, repo=repo, T={}))["T"][c, l, lv] = np.array(
                    [v[w] for w in range(32)]
                )
    for droot in SUPPORT_DIRS:
        for d in store.list_dirs_with(droot, "windows.csv"):
            key = d.split("/")[-1]
            if ".rot1" in key or ".rot2" in key:
                continue
            meta = store.read_json(f"{d}/meta.json")
            t_map = collections.defaultdict(dict)
            for r in store.read_csv_rows(f"{d}/windows.csv"):
                if r["variant"] == "a" and r["scheme"].startswith("u"):
                    t_map[r["corpus"], r["lang"], int(r["scheme"][1:])][int(r["window"])] = (
                        float(r["n"]),
                        float(r["kl"]),
                    )
            m = out.setdefault(norm(meta["repo"]), dict(family=meta["family"], repo=meta["repo"], T={}))
            for k, v in t_map.items():
                if len(v) == 32:
                    m["T"].setdefault(k, np.array([v[w] for w in range(32)]))
    return {m: v for m, v in out.items() if v["T"]}


def load_nll():
    """Return {(model_norm, corpus, lang): array([sum_nll_fp, sum_n])}."""
    out = {}
    for repo, _, c, l, rows in iter_pool_extra_rows():
        v = [(-float(r["lp_fp_sum"]), float(r["n"])) for r in rows if r["scheme"] == "fp"]
        if len(v) == 32:
            out[norm(repo), c, l] = np.sum(v, 0)
    for droot in SUPPORT_DIRS:
        for d in store.list_dirs_with(droot, "windows.csv"):
            if ".rot1" in d or ".rot2" in d:
                continue
            m = norm(store.read_json(f"{d}/meta.json")["repo"])
            t_map = {}
            for r in store.read_csv_rows(f"{d}/windows.csv"):
                if r["variant"] == "a" and r["scheme"] == "fp":
                    t_map.setdefault((r["corpus"], r["lang"]), {})[int(r["window"])] = (
                        float(r["nfp"]),
                        float(r["n"]),
                    )
            for k, v in t_map.items():
                if len(v) == 32:
                    out.setdefault((m, *k), np.sum(list(v.values()), 0))
    return out


def load_p2_noise():
    """Return {(model_norm, corpus, lang): p2_mean}."""
    out = {}
    for repo, _, c, l, rows in iter_pool_extra_rows():
        v = [(float(r["p2_sum"]), float(r["n"])) for r in rows if r["scheme"] == "fp"]
        if len(v) == 32:
            q = np.sum(v, 0)
            out[norm(repo), c, l] = q[0] / q[1]
    for droot in (*SUPPORT_DIRS, "cache/siblings_9b"):
        for d in store.list_dirs_with(droot, "tokens_summary.csv"):
            if ".rot1" in d or ".rot2" in d or ".rotpre" in d:
                continue
            m = norm(store.read_json(f"{d}/meta.json")["repo"])
            for r in store.read_csv_rows(f"{d}/tokens_summary.csv"):
                if r["scheme"] == "u16" and r.get("p2_mean"):
                    out.setdefault((m, r["corpus"], r["lang"]), float(r["p2_mean"]))
    if store.exists("meta/p2_extra.csv"):
        for r in store.read_csv_rows("meta/p2_extra.csv"):
            out.setdefault((r["model"], r["corpus"], r["lang"]), float(r["p2_mean"]))
    return out


def lkl(m, corpus, lang, lv, w):
    t = m["T"][corpus, lang, lv]
    return np.log((w @ t[:, 1]) / (w @ t[:, 0]))


def delta_bits(m, corpus, lang, w, tgt=16):
    grid = (3, 4, 5, 6, 8, 11, 16, 23, 32, 64) if corpus == "flores" else (8, 11, 16, 23, 32, 64)
    avail = lambda x: sorted(lv for (cc, ll, lv) in m["T"] if cc == corpus and ll == x and lv in grid)
    if tgt not in avail("eng") or len(avail(lang)) < 3:
        return None
    gs = avail(lang)
    y = np.stack([lkl(m, corpus, lang, lv, w) for lv in gs], 1)
    target = lkl(m, corpus, "eng", tgt, w)
    b, _ = crossing(np.log2(gs), y, target)
    d = b - np.log2(tgt)
    flat = np.isnan(d)
    d[flat] = np.where(y[flat, -1] > target[flat], 2, -1)
    return np.clip(d, -1, 2)


def d6_slope(d_mat, x_mat, t_mat, w, with_lang):
    n, k = d_mat.shape
    design = np.zeros((n * k, n + 1 + k * with_lang))
    r = np.arange(n * k)
    i, j = r // k, r % k
    design[r, i] = 1
    design[:, n] = t_mat.ravel()
    if with_lang:
        design[r, n + 1 + j] = 1
    s = np.sqrt(w[i])[:, None]
    design = design * s
    y = d_mat.ravel() * s[:, 0]
    x = x_mat.ravel() * s[:, 0]
    x = x - design @ np.linalg.lstsq(design, x, rcond=None)[0]
    denom = x @ x
    return float(x @ y / denom) if denom > 1e-6 * max(1e-12, (x_mat.ravel() ** 2 * w[i]).sum()) else np.nan


def d6_fit(d_mat, x_mat, t_mat, fam, nb=2000):
    fam = np.array(fam)
    fams = sorted(set(fam))
    rng = np.random.default_rng(0)
    one = np.ones(len(fam))
    out = dict(models=len(fam), families=fams)
    for name, with_lang in (("plain", 0), ("language_constants", 1)):
        vals = []
        for _ in range(nb):
            cnt = np.bincount(rng.integers(0, len(fams), len(fams)), minlength=len(fams))
            w = np.array([cnt[fams.index(f)] for f in fam], float)
            keep = w > 0
            vals.append(d6_slope(d_mat[keep], x_mat[keep], t_mat[keep], w[keep], with_lang))
        lo, hi = (float(q) for q in np.nanpercentile(vals, [2.5, 97.5]))
        loo = {f: d6_slope(d_mat[fam != f], x_mat[fam != f], t_mat[fam != f], one[fam != f], with_lang) for f in fams} if len(fams) > 1 else {}
        out[name] = dict(coef=d6_slope(d_mat, x_mat, t_mat, one, with_lang), lo=lo, hi=hi, without_family=loo)
    p = out["plain"]
    v = "refuted" if p["hi"] * np.log(2) < 0.05 else "confirmed" if p["lo"] > 0 and all(x > 0 for x in p["without_family"].values()) else "inconclusive"
    out["verdict"] = ("" if len(fams) >= 4 else "interim: ") + v
    return out


def ntrex_chars():
    return {l: float(np.sum(v)) for l, v in store.read_json("meta/ids_meta.json")["chars"]["ntrex"].items()}


def pool_a_cells(models, nll):
    chars = ntrex_chars()
    adapted = {norm(r["adapted_repo"]) for r in store.read_csv_rows("meta/ADAPT_PAIRS.csv")}
    out = []
    for m in models:
        if m in adapted or models[m]["family"] == "Qwen2.5":
            continue
        for l, g in LANGS.items():
            d = delta_bits(models[m], "ntrex", g, ONE)
            if d is not None:
                x = np.log(nll[m, "ntrex", g][0] / chars[g] / (nll[m, "ntrex", "eng"][0] / chars["eng"]))
                out.append((models[m]["family"], m, l, float(d[0]), float(x)))
    return out


def ci(v):
    return [float(x) for x in np.nanpercentile(v, [2.5, 97.5])]
