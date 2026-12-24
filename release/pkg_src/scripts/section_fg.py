"""Sections F (needle task Qwen3-4B, D1-D4) and G (per-layer KV plans, E1-E3)."""
import numpy as np
from scipy.stats import t as tdist

import local_store as store


def run() -> dict:
    res = {}
    # --- Section F (needle task, Qwen3-4B, 100 contexts, 4 languages) ---
    s_map = {}
    for r in store.read_csv_rows("needle/scores.csv"):
        l, c = r["run"].split("_", 1)
        if r["type"] in ("mk", "mv"):
            s_map.setdefault((l, c, r["type"]), {}).setdefault(int(r["context"]), []).append(float(r["official"]))
    langs = ("en", "pl", "uk", "cs")
    n = 100
    w = np.random.default_rng(23).multinomial(n, np.ones(n) / n, 20000) / n
    a = {}
    for l in langs:
        for c in ("f16", "q5_0", "plan-k0", "q4_0", "plan-en55"):
            mk, mv = s_map[l, c, "mk"], s_map[l, c, "mv"]
            assert len(mk) == len(mv) == n
            a[l, c] = np.array([50.0 * np.mean(mk[k]) + 50.0 * mv[k][0] for k in sorted(mk)])

    def diff(c1, c2, ls=langs):
        x = np.mean([a[l, c1] - a[l, c2] for l in ls], 0)
        lo, hi = np.percentile(w @ x, [2.5, 97.5])
        return dict(point=float(x.mean()), lo=float(lo), hi=float(hi))

    res["F1"] = {c: float(np.mean([a[l, c].mean() for l in langs])) for c in ("f16", "q5_0", "plan-k0", "q4_0")}
    res["F2"] = diff("plan-k0", "q4_0")
    res["F3"] = diff("plan-en55", "q5_0")
    slav_dmg = np.mean([a[l, "q4_0"] - a[l, "f16"] for l in ("pl", "uk", "cs")], 0) - (a["en", "q4_0"] - a["en", "f16"])
    lo4, hi4 = np.percentile(np.random.default_rng(3).multinomial(n, np.ones(n) / n, 20000) / n @ slav_dmg, [2.5, 97.5])
    res["F4"] = dict(point=float(slav_dmg.mean()), lo=float(lo4), hi=float(hi4))

    # --- Section G (per-layer plans: E1 llama.cpp, E2 equal-volume English vs own, E3 mix vs English) ---
    rng = np.random.default_rng(0)
    e1 = {}
    for rel in store.list_files("plans/engine_kl"):
        if not rel.endswith("_ntrex.csv"):
            continue
        model_name = rel.rsplit("/", 1)[1][:-10]
        _, rows = store.read_csv_rows_skip_comments(rel)
        t_map = {}
        for r in rows:
            t_map.setdefault((r["lang"], r["scheme"]), {})[int(r["window"])] = (float(r["n"]), float(r["kl_sum"]))
        if ("ukr", "E") in t_map and ("ukr", "q5_0") in t_map:
            ws = sorted(t_map["ukr", "E"])
            arr_e = np.array([t_map["ukr", "E"][i] for i in ws])
            arr_q = np.array([t_map["ukr", "q5_0"][i] for i in ws])
            ix = rng.integers(0, len(ws), (4000, len(ws)))
            m = lambda arr, i=slice(None): arr[i, 1].sum(-1) / arr[i, 0].sum(-1)
            q_lo, q_hi = np.percentile(np.log(m(arr_e, ix) / m(arr_q, ix)), [2.5, 97.5])
            e1[model_name] = dict(point=float(np.log(m(arr_e) / m(arr_q))), lo=float(q_lo), hi=float(q_hi))
    res["G_E1"] = e1

    sl = ("ukr", "pol", "ces", "bul")
    all_fix = store.list_files("plans/sim_data")
    w_first = {}
    w_mix = {}
    for rel in all_fix:
        parts = rel.split("/")
        fn = parts[-1]
        if not fn.endswith(".csv"):
            continue
        model_name = parts[2]
        if fn.startswith("first_ntrex_") or (fn.startswith("test_ntrex_") and rel.replace("/test_", "/first_") not in all_fix):
            for r in store.read_csv_rows(rel):
                if int(r["window"]) in range(16, 32):
                    acc = w_first.setdefault((model_name, r["lang"]), {}).setdefault(r["scheme"], [0.0, 0])
                    acc[0] += float(r["kl_sum"])
                    acc[1] += int(r["n"])
        if fn.startswith("mix_ntrex_"):
            for r in store.read_csv_rows(rel):
                if int(r["window"]) in range(16, 32):
                    acc = w_mix.setdefault((model_name, r["lang"], r["scheme"]), [0.0, 0, 0])
                    acc[0] += float(r["kl_sum"])
                    acc[1] += int(r["n"])
                    acc[2] += 1

    lk_f = lambda m, l, s: np.log(w_first[m, l][s][0] / w_first[m, l][s][1])
    ms_e2 = sorted({m for m, l in w_first if all((m, x) in w_first and {"E1@5", "E2@5", "X1@5", "X2@5"} <= set(w_first[m, x]) for x in sl)})
    vals_e2 = np.array([np.mean([np.mean([lk_f(m, l, f"E{i}@5") - lk_f(m, l, f"X{i}@5") for i in (1, 2)]) for l in sl]) for m in ms_e2])
    h_e2 = tdist.ppf(0.975, len(vals_e2) - 1) * vals_e2.std(ddof=1) / len(vals_e2) ** 0.5
    res["G_E2"] = dict(n_models=len(vals_e2), point=float(vals_e2.mean()), lo=float(vals_e2.mean() - h_e2), hi=float(vals_e2.mean() + h_e2))

    lk_m = lambda m, l, s: np.log(w_mix[m, l, s][0] / w_mix[m, l, s][1])
    ms_e3 = sorted({k[0] for k in w_mix})
    vals_e3 = np.array([np.mean([lk_m(m, l, "Nq@5") - lk_m(m, l, "E@5") for l in sl]) for m in ms_e3])
    h_e3 = tdist.ppf(0.975, len(vals_e3) - 1) * vals_e3.std(ddof=1) / len(vals_e3) ** 0.5
    res["G_E3"] = dict(n_models=len(vals_e3), point=float(vals_e3.mean()), lo=float(vals_e3.mean() - h_e3), hi=float(vals_e3.mean() + h_e3))
    return res
