#!/usr/bin/env python3
"""Evaluate the H5 `with_7b` rule on the numerical replicate (amendment A1).

analyze_kvlib_h5_h4b.py recomputes only the primary three-size verdict on the replicate; this imports the committed module
without editing it and applies the same function (`h5_verdict`, the `with_7b` call of main()) to the replicate statistics.
Run from the repository root after analyze_kvlib_h5_h4b.py:  python scripts/colab/check_with_7b_replicate.py
"""
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import analyze_kvlib_h5_h4b as A  # noqa: E402

idx = np.random.default_rng(0).integers(0, A.N_WINDOWS, size=(A.BOOT, A.N_WINDOWS))
models = A.H5_MODELS + [A.H5_LARGE]
rep = {m: A.model_stats("h5", m, A.PRIMARY, idx, "replicate") for m in models if A.complete("h5", m, A.PRIMARY, "replicate")}
assert list(rep) == models, list(rep)
w = A.h5_verdict(rep, A.H5_MODELS[0], A.H5_MODELS[1], A.H5_LARGE, models)
primary = json.load(open(f"{A.RUN}/h5/verdict.json"))["with_7b"]
k = A.summarize(rep[A.H5_LARGE])
print("with_7b on the replicate:", w["verdict"], "(a, b, c =", w["a"], w["b"], w["c"], ") | primary:", primary["verdict"])
print("kappa chain, replicate:", [round(x, 3) for x in w["kappa"]], "| primary:", [round(x, 3) for x in primary["kappa"]])
print("(b) ratio 0.5B-7B: %.2f %s | (c) 1.5B-7B: %.2f %s" % (w["ratio_small_minus_large"]["diff"], [round(x, 2) for x in w["ratio_small_minus_large"]["ci"]],
                                                          w["ratio_mid_minus_large"]["diff"], [round(x, 2) for x in w["ratio_mid_minus_large"]["ci"]]))
print("7B replicate: kappa %.2f, ratio_lt4 %.2f %s, rel EN/UK %.1f/%.1f%%" % (k["kappa"], k["ratio_lt4"], [round(x, 2) for x in k["ratio_lt4_ci"]], k["rel_en_pp"], k["rel_uk_pp"]))
