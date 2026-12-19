#!/usr/bin/env python3
"""E11 cross-validation model and tests (results/2026-12-19_survey/PLAN_E11.md).

Fits log(rel_L / rel_EN) = a + b*log(kappa_L) + c*log(phi_L) + eps across models and engines,
evaluates S1 (sign), S2 (model-cluster bootstrap on b), and S3 (LOMO & LOEO CV vs null).
Reads CSV files (table_survey.csv, table_realkv.csv, extra --csv paths) plus existing repo simulator/T30 runs.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import analyze_matched_difficulty as M  # noqa: E402

BOOT = 10000
SEEN_PRIOR_MODELS = {
    "qwen2.5-0.5b", "qwen2.5-1.5b", "qwen2.5-3b", "qwen2.5-7b", "qwen",
    "gemma-2-9b-it", "mamaylm-gemma-2-9b-it-v0.1", "bggpt-gemma-2-9b-it-v1.0",
    "bitnet", "bitnet-b1.58-2b", "eurollm", "eurollm-1.7b", "smollm2", "smollm2-1.7b", "olmo-2-1b",
}


def is_rot_off_backend(backend: str, rot: str = "") -> bool:
    b = (backend or "").lower()
    r = (rot or "").lower()
    return r == "off" or b.endswith("-norot") or b.endswith("_norot") or "norot" in b


def norm_engine_backend(engine: str, backend: str, rot: str = "") -> str:
    if engine == "llama.cpp":
        rot_suffix = "rot_off" if is_rot_off_backend(backend, rot) else "rot_on"
        if backend.startswith("cuda"):
            return f"llama.cpp_cuda_{rot_suffix}"
        if backend.startswith("cpu"):
            return f"llama.cpp_cpu_{rot_suffix}"
    if engine in (
        "tenzo.kv_sim", "tenzo_cpp",
        "llama.cpp_cuda_rot_on", "llama.cpp_cpu_rot_on",
        "llama.cpp_cuda_rot_off", "llama.cpp_cpu_rot_off",
        "llama.cpp_cuda", "llama.cpp_cpu",
    ):
        return engine
    return f"{engine}_{backend}" if backend else engine


def norm_engine_rot_group(engine_backend: str) -> str:
    if engine_backend in ("llama.cpp_cuda_rot_on", "llama.cpp_cpu_rot_on"):
        return "llama.cpp_rot_on"
    if engine_backend in ("llama.cpp_cuda_rot_off", "llama.cpp_cpu_rot_off"):
        return "llama.cpp_rot_off"
    return engine_backend


def load_table_csv(path: pathlib.Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            kv = f"{r['type_k']}/{r['type_v']}" if "type_k" in r else r.get("kv_config", "")
            if kv == "f16/f16":
                continue
            model = r["model"]
            eb = norm_engine_backend(r["engine"], r.get("backend", ""), r.get("rot", ""))
            out.append(dict(
                source=path.name,
                corpus=r["corpus"],
                language=r["language"],
                model=model,
                engine_backend=eb,
                engine_rot_group=norm_engine_rot_group(eb),
                wtype=r.get("wtype", ""),
                kv_config=kv,
                v2_status=r.get("v2_status", "not_checked"),
                rel_en_pp=float(r["rel_en_pp"]),
                rel_l_pp=float(r["rel_l_pp"]),
                R_pp=float(r["R_pp"]),
                R_pp_lo=float(r["R_pp_lo"]),
                R_pp_hi=float(r["R_pp_hi"]),
                kappa=float(r["kappa"]),
                phi=float(r["phi"]),
                seen_prior=(model in SEEN_PRIOR_MODELS),
            ))
    return out


def _eval_sim_dir(corpus: str, model: str, engine_backend: str, wtype: str, score_dir: pathlib.Path,
                  base_name: str, schemes: list[str], langs: list[str], n_win: int) -> list[dict]:
    if not (score_dir / f"{base_name}_en.txt").exists():
        return []
    base_en = M.read_scores(score_dir / f"{base_name}_en.txt")
    if sorted(base_en) != list(range(n_win)):
        return []
    idx = np.random.default_rng(0).integers(0, n_win, size=(BOOT, n_win))
    out = []
    for sch in schemes:
        pen = score_dir / f"{sch}_en.txt"
        if not pen.exists():
            continue
        sch_en = M.read_scores(pen)
        if sorted(sch_en) != list(range(n_win)):
            continue
        S_e, C_e, B_e, D_e, N_e = M.per_window(base_en, sch_en, list(range(n_win)))
        arr_en = dict(S=S_e, C=C_e, B=B_e, D=D_e, N=N_e)
        pt_en = M.stats(arr_en, None)
        bt_en = M.stats(arr_en, idx)
        for lang in langs:
            pbl, psl = score_dir / f"{base_name}_{lang}.txt", score_dir / f"{sch}_{lang}.txt"
            if not (pbl.exists() and psl.exists()):
                continue
            base_l, sch_l = M.read_scores(pbl), M.read_scores(psl)
            if sorted(base_l) != list(range(n_win)) or sorted(sch_l) != list(range(n_win)):
                continue
            S_l, C_l, B_l, D_l, N_l = M.per_window(base_l, sch_l, list(range(n_win)))
            arr_l = dict(S=S_l, C=C_l, B=B_l, D=D_l, N=N_l)
            pt_l = M.stats(arr_l, None)
            bt_l = M.stats(arr_l, idx)
            rel_en_pt = float((pt_en["D"] / pt_en["B"])[0]) * 100
            rel_l_pt = float((pt_l["D"] / pt_l["B"])[0]) * 100
            R_pt = rel_l_pt - rel_en_pt
            R_bt = (bt_l["D"] / bt_l["B"] - bt_en["D"] / bt_en["B"]) * 100
            lo, hi = M.ci(R_bt)
            out.append(dict(
                source="repo_scores",
                corpus=corpus,
                language=lang,
                model=model,
                engine_backend=engine_backend,
                engine_rot_group=norm_engine_rot_group(engine_backend),
                wtype=wtype,
                kv_config=sch,
                v2_status="passed",
                rel_en_pp=rel_en_pt,
                rel_l_pp=rel_l_pt,
                R_pp=R_pt,
                R_pp_lo=lo,
                R_pp_hi=hi,
                kappa=float((pt_l["B"] / pt_en["B"])[0]),
                phi=float((pt_l["N"] / pt_en["N"])[0]),
                seen_prior=(model in SEEN_PRIOR_MODELS),
            ))
    return out


def _eval_nonparallel_t30(base_root: pathlib.Path) -> list[dict]:
    en_dir, uk_dir = base_root / "ppl_kv_v2", base_root / "ppl_kv_v2_uk"
    if not (en_dir / "fp32.txt").exists() or not (uk_dir / "fp32.txt").exists():
        return []
    ben, buk = M.read_scores(en_dir / "fp32.txt"), M.read_scores(uk_dir / "fp32.txt")
    w_en, w_uk = sorted(ben), sorted(buk)
    rng = np.random.default_rng(0)
    idx_en = rng.integers(0, len(w_en), size=(BOOT, len(w_en)))
    idx_uk = rng.integers(0, len(w_uk), size=(BOOT, len(w_uk)))
    out = []
    for sch in ("int8_fused", "tl1_fused", "popcount_fused"):
        pen, puk = en_dir / f"{sch}.txt", uk_dir / f"{sch}.txt"
        if not (pen.exists() and puk.exists()):
            continue
        sen, suk = M.read_scores(pen), M.read_scores(puk)
        _, _, B_e, D_e, N_e = M.per_window(ben, sen, w_en)
        _, _, B_u, D_u, N_u = M.per_window(buk, suk, w_uk)
        rel_en_pt = float(D_e.sum() / B_e.sum()) * 100
        rel_u_pt = float(D_u.sum() / B_u.sum()) * 100
        R_pt = rel_u_pt - rel_en_pt
        rel_en_bt = D_e[idx_en].sum(axis=1) / B_e[idx_en].sum(axis=1)
        rel_u_bt = D_u[idx_uk].sum(axis=1) / B_u[idx_uk].sum(axis=1)
        lo, hi = M.ci((rel_u_bt - rel_en_bt) * 100)
        kappa = float((B_u.sum() / N_u.sum()) / (B_e.sum() / N_e.sum()))
        phi = 1.0  # fixed 511-token windows in both non-parallel splits
        out.append(dict(
            source="t30_tenzo_cpp",
            corpus="t30_wikitext_kobza",
            language="uk",
            model="bitnet-b1.58-2b",
            engine_backend="tenzo_cpp",
            engine_rot_group="tenzo_cpp",
            wtype="i2_s",
            kv_config=sch,
            v2_status="passed",
            rel_en_pp=rel_en_pt,
            rel_l_pp=rel_u_pt,
            R_pp=R_pt,
            R_pp_lo=lo,
            R_pp_hi=hi,
            kappa=kappa,
            phi=phi,
            seen_prior=True,
        ))
    return out


def collect_repo_sim_and_cpp(root: pathlib.Path) -> list[dict]:
    cells = []
    # H3 (simulator, legacy CPU)
    h3 = root / "results/2026-11-24_agent2/H3/scores"
    cells += _eval_sim_dir("flores32_h3", "bitnet", "tenzo.kv_sim", "ternary", h3 / "bitnet", "fp32", ["S3_s4r32", "S13_s4r32", "tenzo_int8"], ["uk"], 32)
    cells += _eval_sim_dir("flores32_h3", "eurollm-1.7b", "tenzo.kv_sim", "legacy", h3 / "eurollm", "fp", ["S3_s4r32", "S13_s4r32", "tenzo_int8"], ["uk"], 32)
    cells += _eval_sim_dir("flores32_h3", "qwen2.5-1.5b", "tenzo.kv_sim", "legacy", h3 / "qwen", "fp", ["S3_s4r32", "S13_s4r32", "tenzo_int8"], ["uk"], 32)
    # H2 flores11 (simulator, legacy CPU)
    h2 = root / "results/2026-11-26_agent2/H2/scores"
    f11_langs = ["de", "pl", "uk", "bg", "fr", "cs", "hu", "el", "es", "fi"]
    cells += _eval_sim_dir("flores11_h2", "bitnet", "tenzo.kv_sim", "ternary", h2 / "bitnet", "fp32", ["S3_s4r32"], f11_langs, 48)
    cells += _eval_sim_dir("flores11_h2", "eurollm-1.7b", "tenzo.kv_sim", "legacy", h2 / "eurollm", "fp", ["S3_s4r32"], f11_langs, 48)
    # H4 smollm2
    h4 = root / "results/2026-12-17_agent2/H4/scores"
    cells += _eval_sim_dir("flores32_h4", "smollm2-1.7b", "tenzo.kv_sim", "legacy", h4 / "smollm2", "fp", ["S3_s4r32", "tenzo_int8"], ["uk"], 32)
    # H5 & H4b (kvlib fp32 T4/A100)
    h5 = root / "results/2026-12-18_kvlib/h5/scores"
    for m in ("qwen2.5-0.5b", "qwen2.5-1.5b", "qwen2.5-3b", "qwen2.5-7b"):
        cells += _eval_sim_dir("flores32_h5", m, "tenzo.kv_sim", "fp32", h5 / m, "fp", ["S3_s4r32", "S3V4_s4r32", "tenzo_int8"], ["uk"], 32)
    h4b = root / "results/2026-12-18_kvlib/h4b/scores"
    for m in ("olmo-2-1b", "olmo-2-7b"):
        cells += _eval_sim_dir("flores32_h4b", m, "tenzo.kv_sim", "fp32", h4b / m, "fp", ["S3_s4r32", "S3V4_s4r32", "tenzo_int8"], ["uk"], 32)
    # T30 Tenzo C++
    cells += _eval_nonparallel_t30(root / "results/2026-11-19_overnight")
    return cells


def fit_ols(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.linalg.lstsq(X, y, rcond=None)[0]


def make_design(cells: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    X = np.column_stack([
        np.ones(len(cells)),
        np.log([c["kappa"] for c in cells]),
        np.log([c["phi"] for c in cells]),
    ])
    y = np.log([c["rel_l_pp"] / c["rel_en_pp"] for c in cells])
    return X, y


def eval_s1(cells: list[dict]) -> dict:
    if not cells:
        return dict(verdict="not_evaluated", n_cells=0)
    n_pos = sum(1 for c in cells if c["R_pp"] > 0 and c["R_pp_lo"] > 0)
    p = n_pos / len(cells)
    v = "confirmed" if p >= 0.80 else "refuted" if p < 0.50 else "inconclusive"
    return dict(verdict=v, n_cells=len(cells), n_R_ci_gt_0=n_pos, frac=p)


def eval_s2(cells: list[dict], boot: int = BOOT, seed: int = 0) -> dict:
    if len(cells) < 3:
        return dict(verdict="not_evaluated", n_cells=len(cells))
    X, y = make_design(cells)
    if np.linalg.matrix_rank(X) < 3:
        return dict(verdict="not_evaluated", n_cells=len(cells), reason="rank < 3")
    beta = fit_ols(X, y)

    models = sorted({c["model"] for c in cells})
    by_m = {m: [i for i, c in enumerate(cells) if c["model"] == m] for m in models}
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(boot):
        picked = rng.choice(models, size=len(models), replace=True)
        idx = np.concatenate([by_m[m] for m in picked])
        Xb, yb = X[idx], y[idx]
        if np.linalg.matrix_rank(Xb) < 3:
            continue
        draws.append(fit_ols(Xb, yb))
    if not draws:
        return dict(verdict="not_evaluated", n_cells=len(cells), reason="bootstrap rank < 3")
    D = np.asarray(draws)
    ci_a = [float(np.percentile(D[:, 0], 2.5)), float(np.percentile(D[:, 0], 97.5))]
    ci_b = [float(np.percentile(D[:, 1], 2.5)), float(np.percentile(D[:, 1], 97.5))]
    ci_c = [float(np.percentile(D[:, 2], 2.5)), float(np.percentile(D[:, 2], 97.5))]
    v = "confirmed" if ci_b[0] > 0 else "refuted" if ci_b[1] < 0 else "inconclusive"
    return dict(
        verdict=v,
        n_cells=len(cells),
        n_models=len(models),
        n_valid_boot=len(draws),
        a=float(beta[0]), a_ci=ci_a,
        b=float(beta[1]), b_ci=ci_b,
        c=float(beta[2]), c_ci=ci_c,
    )


def eval_cv(cells: list[dict], group_key: str) -> dict:
    groups = sorted({c[group_key] for c in cells})
    per_group = {}
    for g in groups:
        tr = [c for c in cells if c[group_key] != g]
        te = [c for c in cells if c[group_key] == g]
        if len(tr) < 3 or not te:
            continue
        X_tr, y_tr = make_design(tr)
        if np.linalg.matrix_rank(X_tr) < 3:
            continue
        beta = fit_ols(X_tr, y_tr)
        X_te, y_te = make_design(te)
        pred = X_te @ beta
        null_pred = float(np.mean(y_tr))
        mae_model = float(np.mean(np.abs(y_te - pred)))
        mae_null = float(np.mean(np.abs(y_te - null_pred)))
        per_group[g] = dict(
            n_cells=len(te),
            mae_model=mae_model,
            mae_null=mae_null,
            beats_null=bool(mae_model < mae_null),
        )
    n_eval = len(per_group)
    n_beat = sum(1 for v in per_group.values() if v["beats_null"])
    frac = n_beat / n_eval if n_eval else float("nan")
    if n_eval == 0:
        verdict = "not_evaluated"
    elif frac >= 2.0 / 3.0:
        verdict = "confirmed"
    elif frac < 0.5:
        verdict = "refuted"
    else:
        verdict = "inconclusive"
    return dict(verdict=verdict, n_groups=n_eval, n_beats_null=n_beat, frac_beats_null=frac, per_group=per_group)


def evaluate_e11(all_cells: list[dict], boot: int = BOOT, seed: int = 0, include_failed_v2: bool = False,
                 is_final: bool = False) -> dict:
    qualifying = [
        c for c in all_cells
        if c["rel_en_pp"] >= 1.0 and (include_failed_v2 or c.get("v2_status", "passed") != "failed")
        and math.isfinite(c["kappa"]) and c["kappa"] > 0 and math.isfinite(c["phi"]) and c["phi"] > 0
    ]
    non_pos_l = [c for c in qualifying if c["rel_l_pp"] <= 0]
    log_cells = [c for c in qualifying if c["rel_l_pp"] > 0]
    unseen_q = [c for c in qualifying if not c.get("seen_prior", False)]
    unseen_log = [c for c in log_cells if not c.get("seen_prior", False)]

    return dict(
        plan="results/2026-12-19_survey/PLAN_E11.md",
        status="final" if is_final else "preliminary_incomplete_data",
        counts=dict(
            total_input_cells=len(all_cells),
            qualifying_rel_en_ge_1=len(qualifying),
            excluded_non_positive_rel_l=len(non_pos_l),
            log_ratio_cells=len(log_cells),
            unseen_qualifying=len(unseen_q),
            unseen_log_ratio=len(unseen_log),
        ),
        S1_all=eval_s1(qualifying),
        S1_unseen=eval_s1(unseen_q),
        S2_all=eval_s2(log_cells, boot=boot, seed=seed),
        S2_unseen=eval_s2(unseen_log, boot=boot, seed=seed),
        S3_lomo_all=eval_cv(log_cells, "model"),
        S3_loeo_all=eval_cv(log_cells, "engine_backend"),
        S3_loeo_rot_group=eval_cv(log_cells, "engine_rot_group"),
        S3_lomo_unseen=eval_cv(unseen_log, "model"),
        non_positive_rel_l_cells=[
            {k: c[k] for k in ("model", "engine_backend", "wtype", "kv_config", "language", "rel_en_pp", "rel_l_pp")}
            for c in non_pos_l
        ],
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", action="append", default=[], help="Additional table_*.csv paths")
    ap.add_argument("--no-defaults", action="store_true", help="Read only --csv paths")
    ap.add_argument("--out-json", default=str(ROOT / "results/2026-12-19_survey/e11_preliminary.json"))
    ap.add_argument("--out-cells", default=str(ROOT / "results/2026-12-19_survey/e11_cells.csv"))
    ap.add_argument("--include-failed-v2", action="store_true")
    ap.add_argument("--final", action="store_true")
    a = ap.parse_args()

    cells: list[dict] = []
    if not a.no_defaults:
        for p in (ROOT / "results/2026-12-19_survey/table_survey.csv", ROOT / "results/2026-12-19_realkv/table_realkv.csv"):
            cells.extend(load_table_csv(p))
        cells.extend(collect_repo_sim_and_cpp(ROOT))
    for p in a.csv:
        cells.extend(load_table_csv(pathlib.Path(p)))

    res = evaluate_e11(cells, boot=BOOT, seed=0, include_failed_v2=a.include_failed_v2, is_final=a.final)
    out_j = pathlib.Path(a.out_json)
    out_j.parent.mkdir(parents=True, exist_ok=True)
    out_j.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")

    qual = [c for c in cells if c["rel_en_pp"] >= 1.0 and (a.include_failed_v2 or c.get("v2_status", "passed") != "failed")]
    if qual:
        out_c = pathlib.Path(a.out_cells)
        with open(out_c, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(qual[0]))
            w.writeheader()
            w.writerows(qual)

    print(json.dumps({k: v for k, v in res.items() if k in ("status", "counts", "S1_all", "S1_unseen", "S2_all", "S3_lomo_all", "S3_loeo_all")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
