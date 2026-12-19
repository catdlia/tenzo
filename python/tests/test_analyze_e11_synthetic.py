#!/usr/bin/env python3
"""Unit tests for scripts/analyze_e11.py on synthetic data (committed before E12 data)."""
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import analyze_e11 as E11  # noqa: E402


def make_synthetic_cells(n_models: int = 9, b_true: float = 0.75, c_true: float = 0.15, noise_sd: float = 0.05,
                         negative_sign: bool = False):
    rng = np.random.default_rng(42)
    engines = ["llama.cpp_cuda_rot_on", "llama.cpp_cuda_rot_off", "llama.cpp_cpu_rot_on", "tenzo.kv_sim", "tenzo_cpp"]
    cells = []
    for mi in range(n_models):
        model = f"synth_model_{mi}"
        for ei, eng in enumerate(engines):
            if (mi + ei) % 2 == 1:
                continue  # sparse engine coverage per model
            for lang_i, (kappa, phi) in enumerate([(1.2, 1.3), (1.7, 1.8), (2.4, 2.2), (3.1, 1.5)]):
                rel_en = float(rng.uniform(2.0, 15.0))
                if negative_sign:
                    rel_l = max(0.2, rel_en * 0.5)
                    R = rel_l - rel_en
                    lo, hi = R - 1.0, R - 0.1
                else:
                    log_ratio = 0.1 + b_true * np.log(kappa) + c_true * np.log(phi) + float(rng.normal(0.0, noise_sd))
                    rel_l = rel_en * float(np.exp(log_ratio))
                    R = rel_l - rel_en
                    lo, hi = R - 0.2, R + 0.2
                cells.append(dict(
                    source="synthetic",
                    corpus="synth_corpus",
                    language=f"l{lang_i}",
                    model=model,
                    engine_backend=eng,
                    engine_rot_group=E11.norm_engine_rot_group(eng),
                    wtype="q8_0",
                    kv_config="q4_0/q4_0",
                    v2_status="passed",
                    rel_en_pp=rel_en,
                    rel_l_pp=rel_l,
                    R_pp=R,
                    R_pp_lo=lo,
                    R_pp_hi=hi,
                    kappa=kappa,
                    phi=phi,
                    seen_prior=(mi < 2),
                ))
    # Inject noise/excluded cells to verify filtering:
    # 1. rel_en_pp < 1.0 (must be excluded even if R < 0)
    cells.append(dict(
        source="synthetic", corpus="synth_corpus", language="uk", model="filtered_low_en",
        engine_backend="llama.cpp_cuda_rot_on", engine_rot_group="llama.cpp_rot_on",
        wtype="q8_0", kv_config="q4_0/q4_0", v2_status="passed",
        rel_en_pp=0.3, rel_l_pp=0.1, R_pp=-0.2, R_pp_lo=-0.4, R_pp_hi=-0.05, kappa=2.0, phi=2.0, seen_prior=False,
    ))
    # 2. v2_status == "failed" (must be excluded by default)
    cells.append(dict(
        source="synthetic", corpus="synth_corpus", language="uk", model="filtered_v2_fail",
        engine_backend="llama.cpp_cuda_rot_on", engine_rot_group="llama.cpp_rot_on",
        wtype="q8_0", kv_config="q4_0/q4_0", v2_status="failed",
        rel_en_pp=50.0, rel_l_pp=10.0, R_pp=-40.0, R_pp_lo=-50.0, R_pp_hi=-30.0, kappa=2.0, phi=2.0, seen_prior=False,
    ))
    # 3. rel_en_pp >= 1.0 and rel_l_pp <= 0 (fails S1, excluded from log-fit with audit count)
    cells.append(dict(
        source="synthetic", corpus="synth_corpus", language="uk", model="edge_neg_l",
        engine_backend="llama.cpp_cuda_rot_off", engine_rot_group="llama.cpp_rot_off",
        wtype="q8_0", kv_config="q4_0/q4_0", v2_status="passed",
        rel_en_pp=2.5, rel_l_pp=-0.5, R_pp=-3.0, R_pp_lo=-4.0, R_pp_hi=-2.0, kappa=2.0, phi=2.0, seen_prior=False,
    ))
    return cells


def main() -> int:
    # Verify rotation-aware engine normalization
    assert E11.norm_engine_backend("llama.cpp", "cuda") == "llama.cpp_cuda_rot_on"
    assert E11.norm_engine_backend("llama.cpp", "cuda-norot") == "llama.cpp_cuda_rot_off"
    assert E11.norm_engine_backend("llama.cpp", "cuda", rot="off") == "llama.cpp_cuda_rot_off"
    assert E11.norm_engine_backend("llama.cpp", "cpu-avx2-kaggle") == "llama.cpp_cpu_rot_on"
    assert E11.norm_engine_backend("llama.cpp", "cpu-avx2-kaggle-norot") == "llama.cpp_cpu_rot_off"
    assert E11.norm_engine_rot_group("llama.cpp_cuda_rot_on") == "llama.cpp_rot_on"
    assert E11.norm_engine_rot_group("llama.cpp_cpu_rot_off") == "llama.cpp_rot_off"

    # Case 1: Positive synthetic ground truth
    cells = make_synthetic_cells(n_models=10, b_true=0.8, c_true=0.1, noise_sd=0.04, negative_sign=False)
    res = E11.evaluate_e11(cells, boot=1000, seed=0)
    assert res["status"] == "preliminary_incomplete_data"
    assert res["counts"]["excluded_non_positive_rel_l"] == 1, res["counts"]
    assert res["counts"]["qualifying_rel_en_ge_1"] == res["counts"]["log_ratio_cells"] + 1
    assert res["S1_all"]["verdict"] == "confirmed", res["S1_all"]
    assert res["S1_unseen"]["verdict"] == "confirmed", res["S1_unseen"]
    assert res["S2_all"]["verdict"] == "confirmed", res["S2_all"]
    assert 0.65 <= res["S2_all"]["b"] <= 0.95, res["S2_all"]
    assert res["S2_all"]["b_ci"][0] > 0, res["S2_all"]
    assert res["S3_lomo_all"]["verdict"] == "confirmed", res["S3_lomo_all"]
    assert res["S3_loeo_all"]["verdict"] == "confirmed", res["S3_loeo_all"]
    assert "llama.cpp_cuda_rot_on" in res["S3_loeo_all"]["per_group"]
    assert "llama.cpp_cuda_rot_off" in res["S3_loeo_all"]["per_group"]
    assert res["S3_loeo_rot_group"]["verdict"] == "confirmed", res["S3_loeo_rot_group"]
    assert set(res["S3_loeo_rot_group"]["per_group"]) == {"llama.cpp_rot_on", "llama.cpp_rot_off", "tenzo.kv_sim", "tenzo_cpp"}
    # Verify filtered models didn't enter S3_lomo_all
    assert "filtered_low_en" not in res["S3_lomo_all"]["per_group"]
    assert "filtered_v2_fail" not in res["S3_lomo_all"]["per_group"]

    # Case 2: Refuted sign S1
    neg_cells = make_synthetic_cells(n_models=6, negative_sign=True)
    res_neg = E11.evaluate_e11(neg_cells, boot=500, seed=0)
    assert res_neg["S1_all"]["verdict"] == "refuted", res_neg["S1_all"]

    # Case 3: Include failed V2 sensitivity check
    res_fail = E11.evaluate_e11(cells, boot=500, seed=0, include_failed_v2=True)
    assert "filtered_v2_fail" in res_fail["S3_lomo_all"]["per_group"]

    print("test_analyze_e11_synthetic: ALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
