# Audit protocol: choices fixed before the stratified numbers were computed

Written by the auditor before running any stratified correlation or any count of on/off effects. **Everything here is post hoc with
respect to the data:** the project's reports (cell tables, the pooled Spearman 0.78 on 103 rows, the survey's 3 of 14, the P1-P5 verdicts) were read first.
The commit order of this file only proves that the strata, the clusters and the pass criterion were not chosen after seeing the stratified results.

## Statistics

- `rel_L` = sum(dNLL_L) / sum(NLL_L of the `f16/f16` base of the same set), pooled over windows, in %. `R = rel_L - rel_EN`, in pp.
- Paired bootstrap over windows: `default_rng(0).integers(0, N, (10000, N))`, a fresh generator per window count, the same indices for EN, L, both rotation modes
  and all models of one corpus; 95% percentile intervals.
- Inputs are read from git objects at pinned commits. No `analyze_*.py` of the project is imported.
- Integrity checks on every file: full window set, `w` NLL equals minus the sum of `lp`, token counts and `ids_sha256` equal to the base, header K/V types equal to the file name, engine commit equal to the pin.

## Block 5: "the gap grows with the harm"

Unit: one cell = (set, K/V configuration), FLORES-32 EN/UK, quantized K or V. x = `rel_EN`, y = `R`. Statistic: Spearman.

- **Set A:** the 103 rows of the bridge (M3), recomputed from score files.
- **Set B:** every committed llama.cpp FLORES-32 cell with Q8_0 weights whose model did not fail V2 (Qwen2.5-7B is out; added back only as a sensitivity row). Secondary: all weight types.
- **Set C:** the ternary/INT8 simulator cells (`S3+s4r32`, `S3V4+s4r32`, `S13+s4r32`, `tenzo_int8`) of all models. Regimes `legacy` and `fp32` are mixed there; that is a limit of the set, stated with the number.
- Strata of A and B: all; without Qwen2.5; engine, rotation on; engine, rotation off; simulator; and each of the last three without Qwen2.5.

Clusters = underlying model. CPU, CUDA, weight types, engine and simulator copies, and `qwen3-8b-base` with and without BOS are one cluster. Sensitivity: base and adapted models merged into one family
(Gemma-2-9B group, Gemma-2-27B group, Gemma-3-12B group, Spectra 1.5B pair, Spectra 2.4B pair).

Bootstrap over clusters: 10 000 resamples of clusters with replacement, seed 0, all rows of a drawn cluster enter. **With fewer than 5 clusters the interval is "not estimable" and is not printed.**

One point per model: configuration `q4_0/q4_0`, Q8_0 weights, one set per model, rotation on and off separately.

**Criterion.** The thesis "the language gap grows with the harm" holds beyond Qwen2.5 only if, without Qwen2.5, the model-clustered interval lies above 0 in **both** engine strata of set B (rotation on, rotation off)
**and** in both one-point-per-model versions. If only some of the four are above 0 it is "not established". If none is, it does not hold.

Coupling: `R` contains `-rel_EN`, so noise in `rel_EN` pushes the correlation down; x and y are not independent measurements. As a check the same Spearman is computed with x from even windows and y from odd windows.

## Block 6: rotation

- Pairs: every model with committed engine sets in both modes on the same device and weights. `dR = R(on) - R(off)`; paired bootstrap.
- The count "in how many models" uses K-only `q4_0/f16`; `q4_0/q4_0` is printed next to it. An effect = the 95% interval of `dR` excludes 0. Expected false positives at 5% are printed with the count.
- Qwen2.5-7B is shown with its label (V2 failed; passes the post hoc A4 reference) and is counted separately.

## Collapse and safety

- Collapse: the registered definition of the bridge, lower bound of `rel_EN` above +10 pp.
- `q8_0/q8_0`: the registered rule P1/P12c, interval of `R` inside [-0.2, +0.2] pp. `q8_0/q4_0` has no registered safety rule: absolute harm and `R` are listed, descriptively.
