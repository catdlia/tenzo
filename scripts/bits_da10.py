#!/usr/bin/env python3
"""Pre-registered analyzer for Experiment D-A10 (results/2026-12-24_agy/PLAN_DA10.md).

    python3 scripts/bits_da10.py DA10_DIR [cuda|cpu]
    python3 scripts/bits_da10.py selftest

Evaluates BOTH verdicts in a single run without merging them:
  - primary:   q4_0 (default llama.cpp 7b923e6 with Hadamard rotation)
  - secondary: q4_0_norot (mode without rotation, as before b8624; rest of engine code is 7b923e6)
"""
import csv
import json
import pathlib
import sys

import numpy as np

import bits_analyze as A
import bits_gain as G
import bits_gguf as GG
import bits_support as B
import bits_weights as W
import da10_kv_kl as D10

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results/2026-12-24_agy"
KEYS = ("eng", *B.LANGS)
ALL_SCHEMES = ("q8_0", "q5_0", "q4_0", "q4_0_norot")

WORDING_Q4_DEFAULT = {
    "підтверджено": "У llama.cpp із типовим KV-кешем q4_0 (з обертанням Адамара) порядок семи неанглійських мов усередині моделі збігається з передбаченням симулятора (u16) на рівні заданого порогу; рушій відтворює те, що передбачив симулятор (це не новий незалежний доказ, бо симулятор уже містить обертаний q4_0).",
    "спростовано": "У llama.cpp із типовим KV-кешем q4_0 порядок мов не досягає заданого порогу збігу із симулятором (hi < 0.5); висновки щодо порядку мов у кеші не переносяться зі симулятора на рушій.",
    "невизначено": "Збіг порядку мов між типовим q4_0 у llama.cpp і симулятором (u16) залишається невизначеним за записаним правилом; інтервал або перевірка на різних вікнах чи рангах не дають однозначної відповіді.",
}

WORDING_Q4_NOROT = {
    "підтверджено": "У llama.cpp 7b923e6 із KV-кешем q4_0 у режимі без обертання, як до b8624 (решта коду рушія нова), порядок семи мов усередині моделі також збігається із симулятором (u16) за заданим порогом.",
    "спростовано": "У llama.cpp 7b923e6 у режимі без обертання, як до b8624 (решта коду рушія нова), порядок мов не досягає порогу збігу із симулятором (hi < 0.5).",
    "невизначено": "Для q4_0 у режимі без обертання, як до b8624 (решта коду рушія нова), збіг порядку мов із симулятором залишається невизначеним за записаним правилом.",
}


def verdict_da10(o: dict, cross: float, n_models: int) -> str:
    if n_models < 6:
        return "опис, без вердикту"
    if o["hi"] < 0.5:
        return "спростовано"
    ok = o["lo"] > 0.5 and sum(v > 0 for v in o["spearman"]) >= 5 and cross > 0.5
    return "підтверджено" if ok else "невизначено"


def combined_wording(v_def: str, v_nr: str) -> str:
    if v_def == "підтверджено" and v_nr == "спростовано":
        return "Порядок мов у справжньому KV-кеші q4_0 залежить від обертання Адамара: із типовим обертанням (b8624 і новіше) рушій відтворює порядок симулятора, а в режимі без обертання, як до b8624 (решта коду нова) — ні."
    if v_def == "підтверджено" and v_nr == "невизначено":
        return "Із типовим обертанням q4_0 відтворює порядок симулятора, а в режимі без обертання, як до b8624, збіг за записаним правилом не встановлено."
    return ""


def read(root, dev="cuda"):
    """Load only models whose recorded gates passed AND whose context metadata independently passes rotation_ok."""
    out = {}
    for p in sorted(pathlib.Path(root).glob(f"*.{dev}/meta.json")):
        m = json.loads(p.read_text(encoding="utf-8"))
        if not m.get("gates", {}).get("pass"):
            print(f"GATE FAILED, excluded: {p.parent.name}")
            continue
        rot_ok, rot_detail = D10.check_rotation_meta(m.get("contexts", {}))
        if not rot_ok:
            print(f"ROTATION GATE FAILED, excluded: {p.parent.name} {json.dumps(rot_detail)}")
            continue
        s_map = {}
        for x in KEYS:
            w = {}
            with open(p.parent / f"ntrexkv_{x}.csv", encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    w.setdefault(r["scheme"], []).append((float(r["kl_sum"]), int(r["n"])))
            s_map[x] = {k: np.array(w[k], float).T for k in ALL_SCHEMES}
            assert all(v.shape[1] == 32 for v in s_map[x].values()), (p, x)
        out[p.parent.name.rsplit(".", 1)[0]] = (s_map, m)
    return out


def _sim_ggml_q4_ln_ratio(ms, data, models):
    """Descriptive direct check: ln(KL_engine / KL_sim) for rotated q4_0 vs ggml:q4_0:q4_0:hada[:norm]."""
    out = {"by_model": {}, "by_lang": {}}
    by_lang = {x: [] for x in KEYS}
    for n in ms:
        m = models[n]
        sch = next((k[4] for k in m.S if k[0] == "ntrex" and k[1] == "a" and k[2] == "eng" and k[4].startswith("ggml:q4_0")), None)
        if sch is None:
            continue
        s_eng = data[n][0]
        k_idx, n_idx = A.SUMS.index("kl"), A.SUMS.index("n")
        row = {}
        for x in KEYS:
            eng_per = s_eng[x]["q4_0"][0].sum() / s_eng[x]["q4_0"][1].sum()
            sim_arr = m.S["ntrex", "a", x, "", sch]
            sim_per = sim_arr[k_idx].sum() / sim_arr[n_idx].sum()
            val = float(np.log(eng_per / sim_per))
            row[x] = val
            by_lang[x].append(val)
        out["by_model"][n] = {"sim_scheme": sch, "ln_kl_engine_over_sim": row}
    for x, vals in by_lang.items():
        if vals:
            out["by_lang"][x] = float(np.mean(vals))
    return out


def _load_da7_q4km(ms):
    gguf_dir = ROOT / "results/2026-12-22_support/gguf"
    out = {}
    for n in ms:
        p = gguf_dir / f"{n}.cuda"
        if not (p / "meta.json").exists():
            continue
        m = json.loads((p / "meta.json").read_text(encoding="utf-8"))
        if not m.get("gates", {}).get("pass"):
            continue
        d = {}
        for x in KEYS:
            rows = []
            with open(p / f"ntrexgguf_{x}.csv", encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    if r["scheme"] == "Q4_K_M":
                        rows.append((float(r["kl_sum"]), int(r["n"])))
            d[x] = np.array(rows, float).T
        out[n] = d
    return out


def analyse(data, models, C, noise=None, da7=None, say=print):
    ch = json.loads((B.OUT / "ids_meta.json").read_text(encoding="utf-8"))["chars"]["ntrex"]
    even = np.zeros((1, C.shape[1]))
    even[0, ::2] = 1
    mean = lambda s, c: (c @ s[0]) / (c @ s[1])
    ms = sorted(data)
    D, cache, cross, nll, tok, fam = {q: {} for q in ALL_SCHEMES}, {}, {q: {} for q in ALL_SCHEMES}, {}, {}, {}
    rows = []

    for n in ms:
        s_map, _ = data[n]
        m = models[n]
        fam[n] = m.family
        e_fp = m.S["ntrex", "a", "eng", "", "u16"]
        n_idx = A.SUMS.index("n")
        for x in B.LANGS:
            s_fp = m.S["ntrex", "a", x, "", "u16"]
            for q in ALL_SCHEMES:
                dg = lambda c, q=q: GG.half_log(mean(s_map[x][q], c), mean(s_map["eng"][q], c))
                D[q].setdefault(n, {})[x] = dg(C)
                cross[q].setdefault(n, {})[x] = [
                    float(v[0]) for v in (dg(even), B.delta16(m, "ntrex", x, 1 - even)[0], dg(1 - even), B.delta16(m, "ntrex", x, even)[0])
                ]
            cache.setdefault(n, {})[x] = B.delta16(m, "ntrex", x, C)[0]
            lc = lambda k: float(np.log(s_fp[A.SUMS.index(k)].sum() / sum(ch[x])) - np.log(e_fp[A.SUMS.index(k)].sum() / sum(ch["eng"])))
            nll.setdefault(n, {})[x], tok.setdefault(n, {})[x] = lc("nfp"), lc("n")
            for q in ALL_SCHEMES:
                q_ci = A.ci(D[q][n][x])
                rows.append([n, m.family, x, q, q_ci["point"], q_ci["lo"], q_ci["hi"]])

    T = lambda d: np.stack([[d[n][x] for x in B.LANGS] for n in ms])
    K = T(cache)
    V = {"models": ms, "arms": {}, "secondary": {}}

    for arm, wording in (("q4_0", WORDING_Q4_DEFAULT), ("q4_0_norot", WORDING_Q4_NOROT)):
        M = T(D[arm])
        o = W.order(M, K)
        cr = float(np.mean([(W.corr(np.array([cross[arm][n][x][0] for x in B.LANGS]), np.array([cross[arm][n][x][1] for x in B.LANGS]))
                             + W.corr(np.array([cross[arm][n][x][2] for x in B.LANGS]), np.array([cross[arm][n][x][3] for x in B.LANGS]))) / 2 for n in ms]))
        slope = B.d6(D[arm], nll, tok, fam, set(), ()) if len(ms) >= 2 else None
        vd = verdict_da10(o, cr, len(ms))
        res_fn = lambda v: v - v.mean(1, keepdims=True) - v.mean(0, keepdims=True) + v.mean()
        arm_res = {
            "verdict": vd,
            "wording": wording.get(vd, ""),
            "order": o,
            "r_different_windows": cr,
            "r_without_language_means": float(W.corr(res_fn(M[:, :, 0]).ravel(), res_fn(K[:, :, 0]).ravel())),
            "r_without_one_model": {m: float(W.corr(np.delete(M[:, :, 0], i, 0), np.delete(K[:, :, 0], i, 0)).mean()) for i, m in enumerate(ms)},
            "r_without_one_language": {m: {x: float(W.corr(np.delete(M[i, :, 0], j), np.delete(K[i, :, 0], j))) for j, x in enumerate(B.LANGS)} for i, m in enumerate(ms)},
            "levels": W.levels({"engine_kv": M})["engine_kv"],
            "slope_beside": slope["nll"] if slope else None,
        }
        if noise and set(ms) <= set(noise):
            N = T(noise)
            arm_res["against_equal_noise"] = {
                "r_noise_cache": W.order(N, K),
                "r_engine_minus_r_noise": GG.r_difference(M, N, K),
            }
        V["arms"][arm] = arm_res

    V["combined_wording"] = combined_wording(V["arms"]["q4_0"]["verdict"], V["arms"]["q4_0_norot"]["verdict"])
    V["secondary"]["by_scheme_vs_cache"] = {q: {"order": W.order(T(D[q]), K), "level": W.levels({"s": T(D[q])})["s"]} for q in ("q8_0", "q5_0")}
    V["secondary"]["r_q4_0_vs_q4_0_norot"] = W.order(T(D["q4_0"]), T(D["q4_0_norot"]))
    V["secondary"]["ln_kl_engine_over_sim_q4_0"] = _sim_ggml_q4_ln_ratio(ms, data, models)
    if da7 and set(ms) <= set(da7):
        G7 = np.stack([[GG.half_log(mean(da7[n][x], C), mean(da7[n]["eng"], C)) for x in B.LANGS] for n in ms])
        V["secondary"]["r_against_da7_q4_k_m"] = {
            "q4_0": W.order(T(D["q4_0"]), G7),
            "q4_0_norot": W.order(T(D["q4_0_norot"]), G7),
        }

    # Same-text KL ratio vs English (descriptive)
    st = {}
    for q in ALL_SCHEMES:
        mat = np.array([[np.log(data[n][0][x][q][0].sum() / data[n][0]["eng"][q][0].sum()) for x in B.LANGS] for n in ms])
        st[q] = {"geomean_7": float(np.exp(mat.mean())), "uk": float(np.exp(mat[:, list(B.LANGS).index("ukr")].mean()))}
    V["secondary"]["same_text_kl_ratio_vs_eng"] = st

    f = lambda q: "{point:+.2f} [{lo:+.2f}, {hi:+.2f}]".format(**q)
    say("models", ms)
    for arm in ("q4_0", "q4_0_norot"):
        a = V["arms"][arm]
        say(f"{arm:10s} verdict: {a['verdict']} | r {f(a['order'])} | cross {a['r_different_windows']:+.2f} | spearman {[round(v, 2) for v in a['order']['spearman']]}")
    if V["combined_wording"]:
        say("combined:", V["combined_wording"])
    return V, rows


def selftest():
    """Verify same-order confirmed 5/5, shuffled <=1/40, and broken norot metadata rejected by read()."""
    import tempfile
    C, models = GG.windows()[:2001], GG.cache_models(GG.SIX)
    k_idx, n_idx = A.SUMS.index("kl"), A.SUMS.index("n")
    rng = np.random.default_rng(1)
    count = {}
    for tag, runs in (("same", 5), ("shuffled", 40)):
        for _ in range(runs):
            data = {}
            for n, m in models.items():
                src = dict(zip(KEYS, ["eng", *(rng.permutation(B.LANGS) if tag == "shuffled" else B.LANGS)]))
                s_map = {}
                for x in KEYS:
                    own, s = m.S["ntrex", "a", x, "", "u16"], m.S["ntrex", "a", src[x], "", "u16"]
                    per = s[k_idx].sum() / s[n_idx].sum() * own[n_idx] * rng.lognormal(0, 0.15, own.shape[1])
                    s_map[x] = {
                        "q8_0": np.stack([per * 0.1, own[n_idx]]),
                        "q5_0": np.stack([per * 0.4, own[n_idx]]),
                        "q4_0": np.stack([per * 1.0, own[n_idx]]),
                        "q4_0_norot": np.stack([per * 1.2, own[n_idx]]),
                    }
                data[n] = (s_map, {})
            V, _ = analyse(data, models, C, say=lambda *a: None)
            for arm in ("q4_0", "q4_0_norot"):
                key = (tag, arm, V["arms"][arm]["verdict"])
                count[key] = count.get(key, 0) + 1
    print(count)
    assert count.get(("same", "q4_0", "підтверджено"), 0) == 5, count
    assert count.get(("same", "q4_0_norot", "підтверджено"), 0) == 5, count
    assert count.get(("shuffled", "q4_0", "підтверджено"), 0) <= 1, count
    assert count.get(("shuffled", "q4_0_norot", "підтверджено"), 0) <= 1, count

    # Verify read() independently rejects a misconfigured q4_0_norot even if meta.gates.pass were True.
    with tempfile.TemporaryDirectory() as td:
        d = pathlib.Path(td) / "tinyllama-1.1b.cuda"
        d.mkdir()
        bad_meta = {
            "gates": {"pass": True},
            "contexts": {
                "f16": {"n_rot_k": [0], "n_rot_v": [0]},
                "self": {"n_rot_k": [0], "n_rot_v": [0]},
                "q8_0": {"n_rot_k": [64], "n_rot_v": [64]},
                "q5_0": {"n_rot_k": [64], "n_rot_v": [64]},
                "q4_0": {"n_rot_k": [64], "n_rot_v": [64]},
                "q4_0_norot": {"n_rot_k": [64], "n_rot_v": [64]},
            },
        }
        (d / "meta.json").write_text(json.dumps(bad_meta), encoding="utf-8")
        loaded = read(td, "cuda")
        assert loaded == {}, f"Expected broken norot run to be rejected, got {list(loaded)}"
    print("bits_da10 selftest: PASS (same 5/5 both arms; shuffled <=1/40; broken norot rejected)")


def main(root, dev="cuda"):
    data = read(root, dev)
    data = {n: v for n, v in data.items() if n in GG.SIX}
    if not data:
        raise SystemExit("no model with passed gates")
    C, models = GG.windows(), GG.cache_models(data)
    noise = {n: G.equal_noise(p, models[n], C) for n in data for p in (B.OUT / "iso").glob(f"{n}.*") if p.is_dir()}
    da7 = _load_da7_q4km(list(data))
    V, rows = analyse(data, models, C, noise=noise, da7=da7)
    V["device"] = dev
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    A.write_csv(OUT_DIR / "da10.csv", ["model", "family", "lang", "scheme", "value", "lo", "hi"], rows)
    (OUT_DIR / "da10.json").write_text(json.dumps(V, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    if sys.argv[1] == "selftest":
        selftest()
    else:
        main(*sys.argv[1:3])
