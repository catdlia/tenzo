#!/usr/bin/env python3
"""B0 of the T54 task (results/2026-12-19_ggmlbridge/): the V2 check of Qwen2.5-7B, taken apart. Reads committed score files only;
no model is run. Writes results/2026-12-19_ggmlbridge/b0/{b0_v2_table,b0_triangle,b0_tokens,b0_verdict_sensitivity}.json and b0_tables.md.

  1. V2 table of every T53 model: reference (regime, device), pooled ratios, rule, pass, and whether the rule was committed
     before the data it judges (git commit times of the rule and of the first commit of the evidence file).
  2. Triangle llama.cpp / HF-legacy / HF-fp32-like on the same windows (Qwen2.5-7B, Qwen2.5-1.5B, EuroLLM-1.7B).
  3. Token level: llama.cpp f16/f16 against HF legacy and against HF legacy32 (7B); the same for the 1.5B for comparison.
  4. Do the P1-P4 verdicts of Qwen2.5-7B change if the base were taken from the HF reference instead of llama.cpp's own f16/f16?

Statistics as in T53: pooled over windows, paired bootstrap over windows, 10 000 resamples, seed 0, 95% percentile.
"""
from __future__ import annotations

import json
import pathlib
import subprocess
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import analyze_realkv as AR  # noqa: E402

R = ROOT / "results/2026-12-19_realkv"
OUT = ROOT / "results/2026-12-19_ggmlbridge/b0"
H3 = ROOT / "results/2026-11-24_agent2/H3"
H5 = ROOT / "results/2026-12-18_kvlib/h5/scores"
LANGS = ("en", "uk")


def read(p):
    """window -> (scored tokens, NLL header value, per-token log-probs)"""
    out, cur = {}, None
    for ln in open(p):
        if ln.startswith("w "):
            t = ln.split()
            cur = int(t[1])
            out[cur] = [int(t[2]), float(t[3]), None]
        elif ln.startswith("lp ") and cur is not None:
            out[cur][2] = np.array(ln.split()[1:], float)
    return out


def lps(prefix, lang, ws):
    d = read(f"{prefix}_{lang}.txt")
    return [d[w][2] for w in ws]


def nll(prefix, lang, ws):
    return np.array([-lp.sum() for lp in lps(prefix, lang, ws)])


def git(*a):
    return subprocess.run(["git", "-C", str(ROOT), *a], capture_output=True, text=True, check=True).stdout.strip()


def when(commit):
    return git("log", "-1", "--format=%h %ad", "--date=format:%d.%m %H:%M", commit)


def first_commit(path):
    out = git("log", "--diff-filter=A", "--format=%h %ad", "--date=format:%d.%m %H:%M", "--", str(path.relative_to(ROOT))).splitlines()
    return out[-1] if out else "?"


# ---------------------------------------------------------------------------------------------------------------- 1. V2 table
def v2_table():
    V = R / "validation/v2"
    rows = [
        dict(run="qwen2.5-1.5b.cpu.q8_0", files=[V / "v2_qwen2.5-1.5b.cpu.q8_0.json"], ref="HF fp32 (T4, committed kvlib H5)", ref_regime="fp32",
             ref_device="cuda T4", rule_commit="5cf5f46", rule="[0.99,1.01]", same_ref_type_as_7b=False),
        dict(run="qwen2.5-1.5b.cpu.f16", files=[V / "v2_qwen2.5-1.5b.cpu.f16.json"], ref="HF fp32 (T4, committed kvlib H5)", ref_regime="fp32",
             ref_device="cuda T4", rule_commit="5cf5f46", rule="[0.998,1.002]", same_ref_type_as_7b=False),
        dict(run="eurollm-1.7b.cpu.q8_0", files=[V / "v2_eurollm-1.7b.cpu.q8_0.json"], ref="HF fp32 (CPU, laptop)", ref_regime="fp32",
             ref_device="cpu", rule_commit="5cf5f46", rule="[0.99,1.01]", same_ref_type_as_7b=False),
        dict(run="eurollm-1.7b.cpu.q8_0 (informational)", files=[V / "v2_eurollm-1.7b.cpu.q8_0_vs_legacy.json"],
             ref="HF legacy (CPU, committed H3 of agent2)", ref_regime="legacy", ref_device="cpu", rule_commit="5cf5f46",
             rule="[0.99,1.01] (the plan's fall-back)", same_ref_type_as_7b=True),
        dict(run="gemma-2-9b-it.cuda.q8_0", files=[V / "v2_gemma-2-9b-it.cuda.q8_0.flores32.json", V / "v2_gemma-2-9b-it.cuda.q8_0.flores11.json"],
             ref="HF legacy (CPU, Kaggle)", ref_regime="legacy", ref_device="cpu", rule_commit="18554c5", rule="[0.99,1.01]", same_ref_type_as_7b=True),
        dict(run="mamaylm-gemma-2-9b-it-v0.1.cuda.q8_0",
             files=[V / "v2_mamaylm-gemma-2-9b-it-v0.1.cuda.q8_0.flores32.json", V / "v2_mamaylm-gemma-2-9b-it-v0.1.cuda.q8_0.flores11.json"],
             ref="HF legacy (CPU, Kaggle)", ref_regime="legacy", ref_device="cpu", rule_commit="18554c5", rule="[0.99,1.01]", same_ref_type_as_7b=True),
        dict(run="bggpt-gemma-2-9b-it-v1.0.cuda.q8_0",
             files=[V / "v2_bggpt-gemma-2-9b-it-v1.0.cuda.q8_0.flores32.json", V / "v2_bggpt-gemma-2-9b-it-v1.0.cuda.q8_0.flores11.json"],
             ref="HF legacy (CPU, Kaggle)", ref_regime="legacy", ref_device="cpu", rule_commit="18554c5", rule="[0.99,1.01]", same_ref_type_as_7b=True),
        dict(run="qwen2.5-7b.cuda.q8_0", files=[V / "v2_qwen2.5-7b.cuda.q8_0.flores32.json"], ref="HF legacy (CPU, Kaggle)", ref_regime="legacy",
             ref_device="cpu", rule_commit="18554c5", rule="[0.99,1.01]", same_ref_type_as_7b=True),
        dict(run="qwen2.5-7b.cuda.q8_0 (A4 diagnostic)", files=[V / "v2_qwen2.5-7b.cuda.q8_0.a4_legacy32.json"],
             ref="HF legacy32 (fp32 activations, bf16-valued weights; CPU, Kaggle)", ref_regime="legacy32", ref_device="cpu",
             rule_commit="7e8fa29", rule="[0.99,1.01] (rule of A2, reference of A4)", same_ref_type_as_7b=False),
    ]
    out = []
    for r in rows:
        ratios, passed, wins = {}, True, set()
        for f in r["files"]:
            j = json.loads(f.read_text())
            for lg, v in j["langs"].items():
                ratios[lg] = round(v["pooled_ratio"], 5)
                wins.add(tuple(v["windows"]))
            passed &= bool(j["passed"])
        jb = json.loads(r["files"][0].read_text())["b"]
        bfile = ROOT / jb[jb.index("results/"):]  # some committed JSON files carry an absolute path of the machine that made them
        bfile = bfile.parent / (bfile.name + "_en.txt")
        out.append(dict(run=r["run"], reference=r["ref"], ref_regime=r["ref_regime"], ref_device=r["ref_device"], ratios=ratios,
                        rule=r["rule"], passed=passed, windows=sorted(map(list, wins)), rule_commit=f'{r["rule_commit"]} ({when(r["rule_commit"])})',
                        reference_data_commit=first_commit(bfile), comparison_commit=first_commit(r["files"][0]),
                        same_reference_type_as_qwen2_5_7b=r["same_ref_type_as_7b"]))
    return out


# ---------------------------------------------------------------------------------------------------------------- 2. triangle
def pooled_ratio(a, b):
    return float(a.sum() / b.sum())


def triangle():
    sets = {
        "qwen2.5-7b": dict(llama=R / "scores/flores32/qwen2.5-7b.cuda.q8_0/f16_f16", legacy=R / "validation/hf_ref/qwen2.5-7b/fp",
                           fp32like=R / "validation/hf_ref_a4/qwen2.5-7b/fp", fp32like_name="legacy32 (CPU)", llama_name="llama.cpp CUDA Q8_0", windows=[range(4)]),
        "qwen2.5-1.5b (Q8_0 weights)": dict(llama=R / "scores/flores32/qwen2.5-1.5b.cpu.q8_0/f16_f16", legacy=H3 / "scores/qwen/fp",
                                            fp32like=H5 / "qwen2.5-1.5b/fp", fp32like_name="fp32 (T4)", llama_name="llama.cpp CPU Q8_0",
                                            windows=[range(4), range(32)]),
        "qwen2.5-1.5b (F16 weights)": dict(llama=R / "scores/flores32/qwen2.5-1.5b.cpu.f16/f16_f16", legacy=H3 / "scores/qwen/fp",
                                           fp32like=H5 / "qwen2.5-1.5b/fp", fp32like_name="fp32 (T4)", llama_name="llama.cpp CPU F16",
                                           windows=[range(4), range(32)]),
        "eurollm-1.7b": dict(llama=R / "scores/flores32/eurollm-1.7b.cpu.q8_0/f16_f16", legacy=H3 / "scores/eurollm/fp",
                             fp32like=R / "validation/hf_ref/eurollm-1.7b/fp", fp32like_name="fp32 (CPU)", llama_name="llama.cpp CPU Q8_0",
                             windows=[range(4)]),
    }
    rows = []
    for name, s in sets.items():
        for wr in s["windows"]:
            ws = list(wr)
            for lg in LANGS:
                a, l, f = (nll(s[k], lg, ws) for k in ("llama", "legacy", "fp32like"))
                rl_leg, rf_leg, rl_f = pooled_ratio(a, l), pooled_ratio(f, l), pooled_ratio(a, f)
                ln = lambda x: float(np.log(x))  # noqa: E731
                rows.append(dict(model=name, windows=f"{ws[0]}-{ws[-1]}", lang=lg, llama=s["llama_name"], fp32like=s["fp32like_name"],
                                 llama_over_legacy=rl_leg, fp32like_over_legacy=rf_leg, llama_over_fp32like=rl_f,
                                 legacy_over_fp32like_pct=100 * (1 / rf_leg - 1),
                                 explained_share=(ln(rf_leg) / ln(rl_leg)) if abs(ln(rl_leg)) > 1e-4 else None,
                                 per_window_legacy_over_fp32like=[round(float(x), 4) for x in l / f],
                                 per_window_llama_over_fp32like=[round(float(x), 4) for x in a / f] if len(ws) <= 4 else None))
    return rows


# ---------------------------------------------------------------------------------------------------------------- 3. tokens
def token_stats(lp_a, lp_b, ids):
    """Delta = NLL_a - NLL_b per token (positive: a is worse). lp_* lists per window."""
    A, B = np.concatenate(lp_a), np.concatenate(lp_b)
    d = B - A  # NLL_a - NLL_b
    pos = np.concatenate([np.arange(len(x)) for x in lp_a])
    win = np.concatenate([np.full(len(x), i) for i, x in enumerate(lp_a)])
    nb = -B
    ad = np.abs(d)
    order = np.argsort(-ad)
    top = max(1, int(round(0.05 * len(d))))
    bins = [(0, 1), (1, 5), (5, 16), (16, 10**9)]
    bpos = {f"pos {lo}-{hi - 1 if hi < 10**9 else 'end'}": dict(n=int(((pos >= lo) & (pos < hi)).sum()),
                                                                mean_delta=float(d[(pos >= lo) & (pos < hi)].mean()),
                                                                mean_abs_delta=float(ad[(pos >= lo) & (pos < hi)].mean())) for lo, hi in bins}
    sb = [(0, 0.5), (0.5, 2), (2, 5), (5, 99)]
    bsur = {f"NLL_b {lo}-{hi}": dict(n=int(((nb >= lo) & (nb < hi)).sum()), mean_delta=float(d[(nb >= lo) & (nb < hi)].mean()),
                                    mean_abs_delta=float(ad[(nb >= lo) & (nb < hi)].mean())) for lo, hi in sb}
    return dict(tokens=int(len(d)), pearson_lp=float(np.corrcoef(A, B)[0, 1]), mean_delta=float(d.mean()), median_delta=float(np.median(d)),
                mean_abs_delta=float(ad.mean()), p95_abs_delta=float(np.percentile(ad, 95)), max_abs_delta=float(ad.max()),
                share_gt_0_1=float((ad > 0.1).mean()), share_gt_0_5=float((ad > 0.5).mean()), share_gt_1=float((ad > 1).mean()),
                share_positive_delta=float((d > 0).mean()),
                top5pct_share_of_abs=float(ad[order[:top]].sum() / ad.sum()), top5pct_share_of_signed=float(d[order[:top]].sum() / d.sum()) if d.sum() else None,
                by_position=bpos, by_surprisal_of_b=bsur,
                per_window_delta_nll=[round(float(x.sum() - y.sum()), 3) for x, y in zip([-v for v in lp_a], [-v for v in lp_b])],
                top10=[dict(window=int(win[i]), scored_index=int(pos[i]), token_id=int(ids[win[i]][pos[i] + 1]), lp_a=round(float(A[i]), 3), lp_b=round(float(B[i]), 3))
                       for i in order[:10]])


def read_ids(path, ws):
    rows = [list(map(int, ln.split())) for ln in open(path) if ln.strip()]
    return [rows[w] for w in ws]


def tokens():
    """Rule 2 of T54: every row names engine, backend, weight type and regime of both sides."""
    sets = {
        "qwen2.5-7b, windows 0-3": (dict(llama=R / "scores/flores32/qwen2.5-7b.cuda.q8_0/f16_f16", legacy=R / "validation/hf_ref/qwen2.5-7b/fp",
                                         l32=R / "validation/hf_ref_a4/qwen2.5-7b/fp"), range(4),
                                    dict(llama="llama.cpp CUDA(T4) Q8_0 f16/f16", legacy="HF legacy bf16 CPU", l32="HF legacy32 CPU")),
        "qwen2.5-1.5b Q8_0, windows 0-3": (dict(llama=R / "scores/flores32/qwen2.5-1.5b.cpu.q8_0/f16_f16", legacy=H3 / "scores/qwen/fp", l32=H5 / "qwen2.5-1.5b/fp"),
                                           range(4), dict(llama="llama.cpp CPU Q8_0 f16/f16", legacy="HF legacy bf16 CPU", l32="HF fp32 CUDA(T4)")),
        "qwen2.5-1.5b Q8_0, windows 0-31": (dict(llama=R / "scores/flores32/qwen2.5-1.5b.cpu.q8_0/f16_f16", legacy=H3 / "scores/qwen/fp", l32=H5 / "qwen2.5-1.5b/fp"),
                                            range(32), dict(llama="llama.cpp CPU Q8_0 f16/f16", legacy="HF legacy bf16 CPU", l32="HF fp32 CUDA(T4)")),
        "qwen2.5-1.5b F16, windows 0-31": (dict(llama=R / "scores/flores32/qwen2.5-1.5b.cpu.f16/f16_f16", legacy=H3 / "scores/qwen/fp", l32=H5 / "qwen2.5-1.5b/fp"),
                                           range(32), dict(llama="llama.cpp CPU F16 f16/f16", legacy="HF legacy bf16 CPU", l32="HF fp32 CUDA(T4)")),
    }
    out = {}
    for tag, (s, ws, lab) in sets.items():
        ws = list(ws)
        for lg in LANGS:
            ids = read_ids(H3 / f"flores_qwen_{lg}.ids", ws)
            lp = {k: lps(s[k], lg, ws) for k in s}
            for pair, (a, b) in {"llama_vs_legacy": ("llama", "legacy"), "llama_vs_fp32like": ("llama", "l32"), "legacy_vs_fp32like": ("legacy", "l32")}.items():
                st = token_stats(lp[a], lp[b], ids)
                st["a"], st["b"] = lab[a], lab[b]
                out.setdefault(tag, {}).setdefault(lg, {})[pair] = st
    return out


# ---------------------------------------------------------------------------------------------------------------- 4. sensitivity
def sensitivity():
    """Re-run P1-P4 for Qwen2.5-7B with the base replaced by rho * (llama.cpp base NLL) per language, rho = NLL_HF / NLL_llama on windows 0-3,
    uniform over windows (an assumption: the HF references exist for four windows only). rho = 1 must reproduce the committed verdicts."""
    run = AR.Run("flores32", R / "scores/flores32/qwen2.5-7b.cuda.q8_0")
    idx = np.random.default_rng(0).integers(0, 32, size=(AR.BOOT, 32))
    cfgs = [c for c in run.configs() if c != AR.BASE]
    arr = {c: run.arrays(c) for c in cfgs}
    refs = {"legacy (planned reference)": R / "validation/hf_ref/qwen2.5-7b/fp", "legacy32 (A4 diagnostic)": R / "validation/hf_ref_a4/qwen2.5-7b/fp"}
    llama = R / "scores/flores32/qwen2.5-7b.cuda.q8_0/f16_f16"
    scen = {"own base (committed verdicts)": {"en": 1.0, "uk": 1.0}}
    for nm, p in refs.items():
        scen[f"base = HF {nm}, rho uniform"] = {lg: pooled_ratio(nll(p, lg, range(4)), nll(llama, lg, range(4))) for lg in LANGS}

    def stat(c, rho):
        res = {}
        for tag, ix in (("point", None), ("boot", idx)):
            rel = {}
            for lg in LANGS:
                a = arr[c][lg]
                B, D = a["B"], a["D"]
                Bp, Dp = rho[lg] * B, D + (1 - rho[lg]) * B  # NLL_cfg = B + D stays; the base changes
                s_b = (Bp.sum(axis=0) if ix is None else Bp[ix].sum(axis=1))
                s_d = (Dp.sum(axis=0) if ix is None else Dp[ix].sum(axis=1))
                rel[lg] = 100 * s_d / s_b
            res[tag] = dict(R_pp=np.atleast_1d(rel["uk"] - rel["en"]), rel_en_pp=np.atleast_1d(rel["en"]), rel_l_pp=np.atleast_1d(rel["uk"]))
        return res

    out = {}
    for sn, rho in scen.items():
        st = {c: stat(c, rho) for c in cfgs}
        o = dict(rho=rho)
        g = lambda c: st.get(c)  # noqa: E731
        if g(("q8_0", "q8_0")):
            v, ci = AR.rule_p1(g(("q8_0", "q8_0"))); o["P1"] = dict(verdict=v, R_ci=ci, R=AR.point(g(("q8_0", "q8_0")), "R_pp"))
        if g(("q4_0", "q4_0")):
            v, ci = AR.rule_p2(g(("q4_0", "q4_0"))); o["P2"] = dict(verdict=v, R_ci=ci, R=AR.point(g(("q4_0", "q4_0")), "R_pp"))
        if g(("f16", "q4_0")) and g(("q4_0", "f16")):
            v, d = AR.rule_contrast(g(("f16", "q4_0")), g(("q4_0", "f16"))); o["P3"] = dict(verdict=v, dR=d["diff"], dR_ci=d["ci"])
        if g(("q8_0", "q4_0")) and g(("q4_0", "q8_0")):
            v, d = AR.rule_contrast(g(("q8_0", "q4_0")), g(("q4_0", "q8_0"))); o["P4"] = dict(verdict=v, dR=d["diff"], dR_ci=d["ci"])
        o["rel_pct"] = {AR.cfg_name(c): dict(en=AR.point(st[c], "rel_en_pp"), uk=AR.point(st[c], "rel_l_pp")) for c in cfgs}
        out[sn] = o
    # exact version on the four windows that have an HF reference: point estimates only (four windows do not support an interval)
    exact = {}
    for nm, p in refs.items():
        e = {}
        for c in cfgs + [AR.BASE]:
            e[AR.cfg_name(c)] = {}
            for lg in LANGS:
                cfg = nll(R / f"scores/flores32/qwen2.5-7b.cuda.q8_0/{AR.cfg_name(c)}", lg, range(4))
                hf = nll(p, lg, range(4))
                own = nll(llama, lg, range(4))
                e[AR.cfg_name(c)][lg] = dict(rel_own_base_pct=100 * (cfg.sum() / own.sum() - 1), rel_hf_base_pct=100 * (cfg.sum() / hf.sum() - 1))
        exact[nm] = e
    return dict(scenarios=out, windows_0_3_point_estimates=exact)


def md_tables(v2, tri, tok, sens):
    L = ["# B0: V2 Qwen2.5-7B, tables (generated by scripts/ggmlbridge_b0.py)", "", "## 1. V2 of every T53 model", "",
         "| run | reference (regime, device) | windows | EN | UK | BG | rule | pass | rule committed | reference scores first committed | comparison first committed | same reference type as the 7B (legacy)? |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in v2:
        rt = r["ratios"]
        L.append(f"| {r['run']} | {r['reference']} | {r['windows'][0][0]}-{r['windows'][0][-1]} | {rt.get('en', '')} | {rt.get('uk', '')} | {rt.get('bg', '')} | {r['rule']} | "
                 f"{'pass' if r['passed'] else '**FAIL**'} | {r['rule_commit']} | {r['reference_data_commit']} | {r['comparison_commit']} | {'yes' if r['same_reference_type_as_qwen2_5_7b'] else 'no'} |")
    L += ["", "## 2. Triangle (pooled NLL ratios on the same windows)", "",
          "| model | windows | lang | llama.cpp | fp32-like ref | llama/legacy | fp32-like/legacy | llama/fp32-like | legacy above fp32-like, % | share of the llama-vs-legacy gap explained by legacy-vs-fp32 |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for r in tri:
        sh = "" if r["explained_share"] is None else f"{100 * r['explained_share']:.0f}%"
        L.append(f"| {r['model']} | {r['windows']} | {r['lang']} | {r['llama']} | {r['fp32like']} | {r['llama_over_legacy']:.5f} | {r['fp32like_over_legacy']:.5f} | "
                 f"{r['llama_over_fp32like']:.5f} | {r['legacy_over_fp32like_pct']:+.2f} | {sh} |")
    L += ["", "## 3. Token level (Delta = NLL_a - NLL_b per token; a, b named in every line)", ""]
    for tag, d in tok.items():
        for lg, pairs in d.items():
            for pn, s in pairs.items():
                bp = s["by_position"]
                L.append(f"- **{tag}, {lg}**: a = {s['a']}; b = {s['b']}: {s['tokens']} tokens; r(lp)={s['pearson_lp']:.5f}; mean(Delta)={s['mean_delta']:+.4f}; "
                         f"mean|Delta|={s['mean_abs_delta']:.4f}; p95|Delta|={s['p95_abs_delta']:.3f}; max|Delta|={s['max_abs_delta']:.2f}; |Delta|>0.1: {100 * s['share_gt_0_1']:.1f}%; "
                         f"|Delta|>0.5: {100 * s['share_gt_0_5']:.1f}%; |Delta|>1: {100 * s['share_gt_1']:.1f}%; Delta>0: {100 * s['share_positive_delta']:.0f}%; "
                         f"top-5% tokens carry {100 * s['top5pct_share_of_abs']:.0f}% of sum|Delta|; mean Delta by scored index: "
                         + ", ".join(f"{k.replace('pos ', '')}: {v['mean_delta']:+.3f}" for k, v in bp.items()))
    L += ["", "Largest deviations (window, scored index, token id, lp_a, lp_b) of the two 7B comparisons that matter:", ""]
    for lg in LANGS:
        for pn in ("llama_vs_legacy", "legacy_vs_fp32like"):
            s = tok["qwen2.5-7b, windows 0-3"][lg][pn]
            L.append(f"- 7B {lg} {pn} (a = {s['a']}; b = {s['b']}): " + "; ".join(
                f"w{t['window']} i{t['scored_index']} id{t['token_id']} {t['lp_a']}/{t['lp_b']}" for t in s["top10"][:5]))
    L += ["", "## 4. Do the verdicts P1-P4 of Qwen2.5-7B depend on the base? (P5 does not apply: the 7B is in no pair)", "",
          "Engine of every configuration: llama.cpp CUDA(T4), Q8_0 weights, FLORES-32 EN/UK, 32 windows. Only the base NLL in the denominator and in the "
          "difference is replaced, by rho x (llama.cpp base NLL), rho from windows 0-3 and assumed uniform.", ""]
    for sn, o in sens["scenarios"].items():
        L.append(f"- **{sn}** (rho EN {o['rho']['en']:.5f}, UK {o['rho']['uk']:.5f}): " + "; ".join(
            f"{k} {o[k]['verdict']} (R CI [{o[k]['R_ci'][0]:.3f}, {o[k]['R_ci'][1]:.3f}] pp)" if k in ("P1", "P2") else
            f"{k} {o[k]['verdict']} (dR CI [{o[k]['dR_ci'][0]:.1f}, {o[k]['dR_ci'][1]:.1f}] pp)" for k in ("P1", "P2", "P3", "P4") if k in o))
    L += ["", "Reading: with the HF legacy base `f16/f16` itself would have rel -4.6% (EN) and -3.7% (UK), because the legacy base NLL is 4.8% / 3.9% higher; "
          "P1 then flips to refuted through the EN-UK difference of that gap (about 0.9 pp), a reference artefact and a mix of regimes that rule 2 forbids, "
          "not a KV effect. With the legacy32 base (the same regime as llama.cpp up to the weights) no verdict changes; the upper end of the P1 interval "
          "moves from 0.095 to 0.172 pp against the threshold 0.2 pp, i.e. the P1 verdict of the 7B is within the base disagreement of four windows."]
    return "\n".join(L) + "\n"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    v2, tri, tok, sens = v2_table(), triangle(), tokens(), sensitivity()
    for n, o in (("b0_v2_table", v2), ("b0_triangle", tri), ("b0_tokens", tok), ("b0_verdict_sensitivity", sens)):
        (OUT / f"{n}.json").write_text(json.dumps(o, indent=1) + "\n")
    (OUT / "b0_tables.md").write_text(md_tables(v2, tri, tok, sens))
    print((OUT / "b0_tables.md").read_text())
    # the rho = 1 scenario must reproduce the committed verdicts
    v = json.loads((R / "verdict.json").read_text())["runs"]["flores32/qwen2.5-7b.cuda.q8_0"]
    s0 = sens["scenarios"]["own base (committed verdicts)"]
    for k in ("P1", "P2", "P3", "P4"):
        assert s0[k]["verdict"] == v[k]["verdict"], (k, s0[k], v[k])
        key = "R" if k in ("P1", "P2") else "dR"
        assert abs(s0[k][key] - v[k][key]) < 1e-9, (k, s0[k], v[k])
    print("rho = 1 reproduces the committed verdicts of qwen2.5-7b P1-P4")


if __name__ == "__main__":
    main()
