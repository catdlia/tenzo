#!/usr/bin/env python3
"""Independent recount of D-A16 first base from raw windows.csv (PLAN §20, §22, §26, amendments 25.12).

Reads ONLY raw data from `origin/claude/2026-12-19-colab` @ 4c92d71e under
`results/2026-12-22_req/core_da16/` via `git show` (no import of scripts/bits_da16.py and no closure verdict read).
Own implementation of the brother measure (delta at English L=16 target on u/w grid, levels 8..64), gates,
paired window bootstrap (10 000 draws, seed 0, same windows for all models/languages) and rule:
  E = mean of four cross contrasts UK-i vs BG-j (ukr and bul sides);
  N = seed contrast of the two runs on the same language, ukr side + bul side;
  repeated if lower(E_ukr)>0 and lower(E_bul)>0 and lower(E - max|N|)>0;
  not repeated (checked first) if upper(E) < 0.12; otherwise undetermined.

Writes only results/2026-12-25_ds/da16/DA16_FIRST_BASE_RECOUNT.json and .md.
"""
from __future__ import annotations

import csv
import io
import json
import math
import pathlib
import subprocess
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[3]
OUT_DIR = pathlib.Path(__file__).resolve().parent
REF = "4c92d71e"
DATA_ROOT = "results/2026-12-22_req/core_da16"
LEVELS = (8, 11, 16, 23, 32, 64)
B = 10000
SEED = 0


def show(path: str) -> str:
    return subprocess.check_output(["git", "-C", str(ROOT), "show", f"{REF}:{DATA_ROOT}/{path}"], text=True)


def load_meta(path: str) -> dict:
    return json.loads(show(path))


def load_windows(rel_dir: str, corpus: str, prefix: str) -> dict:
    text = show(f"{rel_dir}/windows.csv")
    rows = {}
    for r in csv.DictReader(io.StringIO(text)):
        if r["corpus"] != corpus:
            continue
        lang, sch, wi = r["lang"], r["scheme"], int(r["window"])
        rows.setdefault(lang, {}).setdefault(sch, {})[wi] = (
            float(r["n"]), float(r["kl_sum"]), float(r["lp_fp_sum"]), float(r["p2_sum"])
        )
    out = {}
    for lang, by_sch in rows.items():
        out[lang] = {}
        for sch, by_w in by_sch.items():
            ws = sorted(by_w)
            out[lang][sch] = dict(
                w=np.array(ws, dtype=int),
                n=np.array([by_w[w][0] for w in ws], dtype=float),
                kl=np.array([by_w[w][1] for w in ws], dtype=float),
                lp=np.array([by_w[w][2] for w in ws], dtype=float),
                p2=np.array([by_w[w][3] for w in ws], dtype=float),
            )
    return out


def bootstrap_counts(nw: int = 32, b: int = B, seed: int = SEED) -> np.ndarray:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, nw, size=(b, nw))
    C = np.zeros((b + 1, nw), dtype=float)
    C[0] = 1.0
    np.add.at(C, (np.repeat(np.arange(1, b + 1), nw), idx.ravel()), 1.0)
    return C


def crossing_delta(curves: dict[int, np.ndarray], target: np.ndarray) -> np.ndarray:
    """Largest above-to-below crossing in (log2 L, log KL), linear interpolation; delta = b - log2(16)."""
    xs = np.log2(np.array(LEVELS, dtype=float))
    y = np.log(np.maximum(np.stack([curves[L] for L in LEVELS], -1), 1e-300))
    t = np.log(np.maximum(np.asarray(target, dtype=float), 1e-300))
    above = y > t[..., None]
    n = len(LEVELS)
    last = np.where(above.any(-1), n - 1 - np.argmax(above[..., ::-1], -1), -1)
    i = np.clip(last, 0, n - 2)
    y0 = np.take_along_axis(y, i[..., None], -1)[..., 0]
    y1 = np.take_along_axis(y, i[..., None] + 1, -1)[..., 0]
    den = y1 - y0
    den = np.where(np.abs(den) < 1e-300, 1e-300, den)
    b = xs[i] + (t - y0) * (xs[i + 1] - xs[i]) / den
    d = b - 4.0
    d = np.where((b < xs[0] - 1) | (b > xs[-1] + 1), np.nan, d)
    return np.clip(d, -1.0, 2.0)


def delta_all(w: dict, models: list[str], langs: list[str], C: np.ndarray, prefix: str):
    out = {}
    for m in models:
        en = w[m]["eng"][f"{prefix}16"]
        target = (C @ en["kl"]) / (C @ en["n"])
        out[m] = {}
        for lang in langs:
            curves = {}
            for L in LEVELS:
                d = w[m][lang][f"{prefix}{L}"]
                curves[L] = (C @ d["kl"]) / (C @ d["n"])
            out[m][lang] = crossing_delta(curves, target)
    return out


def ci(arr: np.ndarray) -> dict:
    arr = np.asarray(arr, dtype=float)
    good = arr[1:][np.isfinite(arr[1:])]
    return dict(point=float(arr[0]),
                lo=float(np.percentile(good, 2.5)) if len(good) else None,
                hi=float(np.percentile(good, 97.5)) if len(good) else None,
                nan=int((~np.isfinite(arr[1:])).sum()))


def nll(w: dict, model: str, lang: str) -> float:
    d = w[model][lang]["fp"]
    return float(-d["lp"].sum() / d["n"].sum())


def rule(E_ukr: dict, E_bul: dict, E: dict, diff: dict) -> str:
    if E["hi"] is not None and E["hi"] < 0.12:
        return "не повторено"
    if (E_ukr["lo"] is not None and E_bul["lo"] is not None and E_ukr["lo"] > 0
            and E_bul["lo"] > 0 and diff["lo"] is not None and diff["lo"] > 0):
        return "повторено в контрольованому навчанні"
    return "невизначено"


def compute_corpus(base_dir: str, run_dirs: dict[str, str], corpus: str, langs: list[str], prefix: str):
    models = ["base"] + list(run_dirs)
    w = {"base": load_windows(base_dir, corpus, prefix)}
    for name, d in run_dirs.items():
        w[name] = load_windows(d, corpus, prefix)
    nw = len(w["base"]["eng"]["fp"]["n"])
    C = bootstrap_counts(nw, B, SEED)
    d = delta_all(w, models, langs, C, prefix)
    contrasts = {}
    ukr_list, bul_list = [], []
    for i in (1, 2):
        for j in (1, 2):
            uk, bg = f"UK-{i}", f"BG-{j}"
            e_ukr = d[bg]["ukr"] - d[uk]["ukr"]
            e_bul = d[uk]["bul"] - d[bg]["bul"]
            e_mean = 0.5 * (e_ukr + e_bul)
            contrasts[f"{uk}-{bg}"] = dict(
                ukr=ci(e_ukr), bul=ci(e_bul), mean=ci(e_mean),
            )
            ukr_list.append(e_ukr)
            bul_list.append(e_bul)
    E_ukr = np.mean(np.stack(ukr_list, 0), 0)
    E_bul = np.mean(np.stack(bul_list, 0), 0)
    E = 0.5 * (E_ukr + E_bul)
    N_uk = 0.5 * ((d["UK-2"]["ukr"] - d["UK-1"]["ukr"]) + (d["UK-1"]["bul"] - d["UK-2"]["bul"]))
    N_bg = 0.5 * ((d["BG-2"]["bul"] - d["BG-1"]["bul"]) + (d["BG-1"]["ukr"] - d["BG-2"]["ukr"]))
    maxN_pt = max(abs(float(N_uk[0])), abs(float(N_bg[0])))
    maxN = np.maximum(np.abs(N_uk), np.abs(N_bg))
    diff = E - maxN
    diff[0] = E[0] - maxN_pt
    E_ukr_q, E_bul_q, E_q, N_uk_q, N_bg_q, diff_q = map(ci, (E_ukr, E_bul, E, N_uk, N_bg, diff))
    verdict = rule(E_ukr_q, E_bul_q, E_q, diff_q)
    return dict(
        E=E_q, E_ukr=E_ukr_q, E_bul=E_bul_q,
        N_uk=N_uk_q, N_bg=N_bg_q,
        max_abs_N=maxN_pt, E_minus_maxN=diff_q,
        verdict=verdict, contrasts=contrasts,
        n_windows=nw, scheme_prefix=prefix,
        point_deltas={m: {l: float(d[m][l][0]) for l in langs} for m in models},
    )


def main() -> int:
    main_dir = f"measure/main"
    cache_runs = {n: f"{main_dir}/{n}" for n in ("UK-1", "UK-2", "BG-1", "BG-2")}
    wq_runs = {n: f"{main_dir}/{n}_wq" for n in ("UK-1", "UK-2", "BG-1", "BG-2")}

    # ---------- gates on raw metadata and windows ----------
    problems = []
    metas = {}
    for corpus_dir, runs in (("cache", {"base": f"{main_dir}/base", **cache_runs}),
                             ("wq", {"base": f"{main_dir}/base_wq", **wq_runs})):
        for name, d in runs.items():
            m = load_meta(f"{d}/meta.json")
            metas[(corpus_dir, name)] = m
            if float(m.get("eager_max_abs_dlp", 1.0)) >= 1e-3:
                problems.append(f"eager {corpus_dir}/{name}: {m.get('eager_max_abs_dlp')}")
    # same GPU / torch / transformers across all measurement metas
    sigs = set()
    for m in metas.values():
        info = m.get("info", {})
        sigs.add((m.get("gpu_name"), info.get("torch"), info.get("transformers"), info.get("device")))
    if len(sigs) != 1:
        problems.append(f"measurement hardware/software differs: {sorted(map(str, sigs))}")

    # load raw windows for gates
    loaded = {}
    for corpus, langs, base_dir, runs, prefix in (
            ("ntrex", ["eng", "ukr", "deu", "pol", "ces", "bul", "tur", "ell"],
             f"{main_dir}/base", cache_runs, "u"),
            ("wmt24pp", ["eng", "ukr", "bul", "pol"], f"{main_dir}/base", cache_runs, "u"),
            ("ntrexwq", ["eng", "ukr", "bul", "pol"], f"{main_dir}/base_wq", wq_runs, "w")):
        w = {"base": load_windows(base_dir, corpus, prefix)}
        for n, d in runs.items():
            w[n] = load_windows(d, corpus, prefix)
        loaded[corpus] = w
        base = w["base"]
        for lang in langs:
            if lang not in base or "fp" not in base[lang]:
                problems.append(f"missing base {corpus}/{lang}")
                continue
            ref_n = base[lang]["fp"]["n"]
            for name, ww in w.items():
                if lang not in ww or "fp" not in ww[lang]:
                    problems.append(f"missing {name} {corpus}/{lang}")
                    continue
                if not np.array_equal(ww[lang]["fp"]["n"], ref_n):
                    problems.append(f"tokens differ {name} {corpus}/{lang}")
                ks = [ww[lang][f"{prefix}{L}"]["kl"].sum() for L in LEVELS]
                if not np.all(np.isfinite(ks)) or not all(np.diff(ks) < 0):
                    problems.append(f"KL not falling/finite {name} {corpus}/{lang}")

    # NLL gate on WMT24++ (taught language at least 2% lower than base in every run)
    nll_gate = {}
    wb = loaded["wmt24pp"]
    for name in cache_runs:
        taught = "ukr" if name.startswith("UK") else "bul"
        rb, rr = nll(wb, "base", taught), nll(wb, name, taught)
        ok = rr <= 0.98 * rb
        nll_gate[name] = dict(ok=bool(ok), taught=taught, base=rb, run=rr, ratio=rr / rb)
        if not ok:
            problems.append(f"NLL gate failed {name}: {rr / rb:.4f}")

    # training metadata gates
    train_meta = {}
    for name in cache_runs:
        tm = json.loads(show(f"train/{name}/train_meta.json"))
        train_meta[name] = tm
        if not tm.get("loss_finite"):
            problems.append(f"loss_finite false {name}")
        if tm.get("gpu_name") != "NVIDIA A100-SXM4-40GB":
            problems.append(f"training GPU {name}: {tm.get('gpu_name')}")
    if len({tm.get("docs_digest") for tm in train_meta.values()}) != len(train_meta):
        problems.append("docs_digest not distinct across UK-1/UK-2/BG-1/BG-2")
    prep = json.loads(show("prepare.json"))
    if not prep.get("final_overlap_zero") or not prep.get("disjoint_by_sha256"):
        problems.append("prepare dedup/disjoint flags false")
    dedup = json.loads(show("dedup_log.json"))
    if not dedup.get("final_overlap_zero"):
        problems.append("dedup_log final_overlap_zero false")
    for sl in ("UK-1", "UK-2", "BG-1", "BG-2", "ENG"):
        if any(v != 0 for v in dedup.get("slices", {}).get(sl, {}).get("final_overlap", {}).values()):
            problems.append(f"dedup slice {sl} has overlap")
    if problems:
        print("GATES FAILED:", problems)
        return 1

    # ---------- numbers (only after gates) ----------
    res = dict(
        source_ref=REF, bootstrap=dict(draws=B, seed=SEED, n_windows=32, method="paired over windows (same draws for all models/languages)"),
        gates=dict(passed=True, nll_gate=nll_gate, hardware=sorted(map(str, sigs))),
        corpora={},
    )
    res["corpora"]["ntrex"] = compute_corpus(f"{main_dir}/base", cache_runs, "ntrex",
                                             ["eng", "ukr", "deu", "pol", "ces", "bul", "tur", "ell"], "u")
    res["corpora"]["wmt24pp"] = compute_corpus(f"{main_dir}/base", cache_runs, "wmt24pp",
                                               ["eng", "ukr", "bul", "pol"], "u")
    res["corpora"]["ntrexwq"] = compute_corpus(f"{main_dir}/base_wq", wq_runs, "ntrexwq",
                                               ["eng", "ukr", "bul", "pol"], "w")
    for corpus, r in res["corpora"].items():
        print(f"{corpus}: E {r['E']['point']:+.6f} [{r['E']['lo']:+.6f}, {r['E']['hi']:+.6f}] "
              f"ukr {r['E_ukr']['point']:+.6f} bul {r['E_bul']['point']:+.6f} "
              f"N_uk {r['N_uk']['point']:+.6f} N_bg {r['N_bg']['point']:+.6f} max|N| {r['max_abs_N']:.6f} "
              f"E-maxN {r['E_minus_maxN']['point']:+.6f} [{r['E_minus_maxN']['lo']:+.6f}, {r['E_minus_maxN']['hi']:+.6f}] "
              f"-> {r['verdict']}")
    print("nll_gate:", json.dumps(nll_gate, ensure_ascii=False))
    OUT_DIR.joinpath("recount_first_base.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    md = [
        "# D-A16, перша база (Llama-3.2-1B): незалежний перерахунок із сирих windows.csv",
        "",
        f"Джерело: `origin/claude/2026-12-19-colab` @ `{REF}` (`results/2026-12-22_req/core_da16/`).",
        "Код: `results/2026-12-25_ds/da16/recount_da16_first_base.py` (власний код, без імпорту `scripts/bits_da16.py`).",
        "Бутстреп: 10 000, seed 0, парний по 32 вікнах (ті самі вибірки вікон для всіх моделей/мов).",
        "Міра: delta = b − 4 (L=16) за ціллю KL_eng(L=16) на сітці L=8..64, обрізання [−1, 2]; E — середнє 4 перехресних контрастів; "
        "N — середнє двох контрастів зерен (ukr/bul); вердикт: спочатку «не повторено» (верх E < 0.12), далі «повторено» (нижні E_ukr, E_bul, E−max|N| > 0).",
        "",
        "## Гейти",
        f"- Усі гейти пройдено: eager < 1e-3, однакові GPU/torch/transformers ({sorted(map(str, sigs))[0]}), "
        "токени однакові в 5 моделях, KL спадає для всіх клітинок, NLL навченої мови на WMT24++ нижча за базу ≥2% у всіх 4 прогонах, "
        "loss_finite, різні docs_digest, dedup final_overlap_zero=true.",
        "",
        "**NLL gate (WMT24++)**",
        "",
        "| Прогін | Мова | База NLL | Прогін NLL | Відношення | ≥2% спад |",
        "|---|---|---|---|---|---|",
    ]
    for n, g in nll_gate.items():
        md.append(f"| {n} | {g['taught']} | {g['base']:.4f} | {g['run']:.4f} | {g['ratio']:.4f} | {'OK' if g['ok'] else 'FAIL'} |")
    md += [
        "",
        "**Бутстреп 10 000: E, E_ukr, E_bul, N_uk, N_bg, E−max|N|**",
        "",
        "| Корпус | E [95% CI] | E_ukr | E_bul | N_uk | N_bg | max|N| | E−max|N| [95% CI] | Вердикт |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    def q(x):
        return f"{x['point']:+.4f} [{x['lo']:+.4f}, {x['hi']:+.4f}]"
    for corpus in ("ntrex", "wmt24pp", "ntrexwq"):
        r = res["corpora"][corpus]
        md.append(f"| {corpus} | {q(r['E'])} | {q(r['E_ukr'])} | {q(r['E_bul'])} | "
                  f"{q(r['N_uk'])} | {q(r['N_bg'])} | {r['max_abs_N']:.4f} | {q(r['E_minus_maxN'])} | **{r['verdict']}** |")
    md += ["", "## Контрасти по парах", ""]
    for corpus in ("ntrex", "wmt24pp", "ntrexwq"):
        r = res["corpora"][corpus]
        md.append(f"**{corpus}**")
        md.append("")
        md.append("| Пара | ukr (95% CI) | bul (95% CI) | mean (95% CI) |")
        md.append("|---|---|---|---|")
        for pair, c in r["contrasts"].items():
            md.append(f"| {pair} | {q(c['ukr'])} | {q(c['bul'])} | {q(c['mean'])} |")
        md.append("")
    OUT_DIR.joinpath("RECOUNT_FIRST_BASE.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("wrote", OUT_DIR / "RECOUNT_FIRST_BASE.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
