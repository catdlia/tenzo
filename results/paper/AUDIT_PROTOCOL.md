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

# Addendum of 2026-12-22: four analyses asked for by the internal reviews (M10, M12, S1, S11)

Written and pushed before any number of this section was computed. **All four are post hoc.** Already seen by the auditor when the rules were written: `R`, `rel_L` and `kappa` of every model,
the means of C20 (+0.20 with rotation, +0.34 without) and their family intervals, the medians, the range of C26 (−0.43 to +0.47 over 60 cells) and its counts, and that most of the average comes from Qwen3-8B,
OLMo-2-1B, Spectra-FloatLM and MamayLM-12B. Not seen: any mean with a family left out, any loss per character, any average over a subgroup of models, any average per language.
Everything is printed whatever it shows. No result here can upgrade the status of C20 (descriptive, exploratory); it can only limit it.

Common: Q8_0 weights, reference `f16/f16`, the sets and pinned commits of `scripts/recompute_claims.py`. "Outside" = the 19 models (rotation on) or 17 models (off) outside Qwen2.5 that C20 averages; Qwen3-8B is the run without a start token.
Window bootstrap as above. Model bootstrap as in C20: `default_rng(1).integers(0, k, (10000, k))` over the k sorted cluster names; every draw is sum(multiplicity × value of the same window draw) / sum(multiplicity), so **models, not families, have equal weight** unless said otherwise.
Main configuration `q4_0/q4_0`, rotation on; the same with rotation off is reported next to it. Fewer than 5 clusters: no interval.

## M10: leave one family out

- Families: the map of C20 (12 with rotation on, 11 off). Second, wider grouping, "lines", because the map keeps relatives apart: Qwen3, Llama, Mistral, OLMo-2 (1B, 7B), EuroLLM (1.7B, 9B), Gemma-2 (9B and 27B groups), Gemma-3, Spectra (1.5B, 2.4B): 8 lines.
- For each family, and for each line, left out: mean and median of `R` over the remaining models, interval with the remaining families (lines) resampled.
- Mean of family means and of line means: each cluster has the mean of its models, clusters are resampled and have equal weight.
- **Verdict**, separately for on and off and for families and lines: "holds" if every leave-one-out interval lies above 0; "sign holds" if every leave-one-out mean is above 0 but some interval includes 0; "depends on one family" if some leave-one-out mean is at or below 0.

## M12: absolute loss in nats

- `d_L` = 1000 · sum(dNLL_L) / sum(characters_L), in millinats per character; `G = d_UK − d_EN`. Characters (Unicode code points, with spaces) are those of the window texts, committed in `results/2026-11-24_agent2/H3/flores_windows_meta.json` (`en_chars`, `uk_chars`; 32 windows) and,
  for S11, `results/2026-11-26_agent2/H2/flores11_meta.json` (48 windows). All models score the same texts. Characters are resampled with their windows.
- Also: nats per window (texts are translations of each other), and millinats per token, as a check of S7. Main measure: per character.
- Configurations: `q8_0/q8_0`, `q8_0/q4_0`, `f16/q4_0`, `q4_0/f16`, `q4_0/q4_0`. Per model, and mean, median, model and family interval over the outside models.
- **Verdict** for `q4_0/q4_0`, on and off: "the sign does not depend on the relative measure" if the family interval of the mean `G` lies above 0; "it reverses" if below 0; otherwise "not established in nats". The number of models where the signs of `G` and `R` differ is printed.
- Said in advance: if the reference loss per character is higher in Ukrainian, an equal *relative* loss already gives `G > 0`. So `G > 0` is not independent evidence of unequal damage. The reference loss per character of both languages is printed for this reason.
- Known inexactness: without a start token the first token of a window is not scored (Qwen3-8B); its characters stay in the denominator.

## S1: models that know Ukrainian

- **Main criterion (declared):** the developers name Ukrainian as a language of the model. Checked on 2026-12-22, before computing:
  MamayLM-Gemma-2-9B-IT v0.1, MamayLM-Gemma-3-12B-IT v1.0, Lapa-12B-pt (model cards: built for Ukrainian); EuroLLM-1.7B (arXiv:2409.16235, introduction), EuroLLM-9B-Instruct (arXiv:2506.04079, introduction); Qwen3-8B (Qwen3 release post, table of 119 languages).
  6 models, 5 families with rotation on. All others are "not named": the model cards of BgGPT, Mistral-7B-v0.3, OLMo-2 and Spectra do not mention it; the cards of Gemma-2, Gemma-3 and Llama-3.1 are gated and were **not checked**; the Gemma 3 report does not mention it. "Not named" does not mean "does not know".
- Reported: mean and median of `R`, `rel_EN`, `rel_UK` in both groups; the difference of the mean `R`, named minus not named, with families resampled jointly (a family can have models in both groups; draws in which a group is empty are dropped and counted).
- Fixed in advance because Qwen3-8B is known to have the largest gap outside Qwen2.5: the named group without Qwen3-8B (4 families: point only), and the 3 models built for Ukrainian (2 families: point only).
- **Second criterion (measured), without a chosen threshold:** the outside models are split at the median of the Ukrainian `f16/f16` loss per character; models at or below the median are "lower loss". The split is made on the rotation-on set and kept for off. This mixes knowledge of the language with the size of the model.
- **Verdict** for each criterion: "the gap is also present in models that know Ukrainian" if the family interval of their mean `R` lies above 0; "absent" if it lies inside ±0.2 pp and includes 0; otherwise "not established". An interval of the difference that includes 0 is not "no difference".

## S11: each Slavic language

- FLORES 48-window corpus, rotation on, the same 12 survey models for every language, in the fixed order uk, bg, pl, cs, and de as the non-Slavic reference. Configurations `q8_0/q8_0`, `q8_0/q4_0`, `q4_0/q4_0`.
- Per model and language: `rel_L`, `R`. Per language: mean and median of `rel_L` and `R`, model and family interval, number of model intervals above and below 0, mean token ratio to English, and `G` in millinats per character.
- Difference of the mean `R` to Ukrainian (bg, pl, cs, de), paired by model and window, families resampled. **No ranking**, no "Slavic effect": five languages share one English run per model, 4 differences are read without a correction, and de is one language.
- Separate rows, never in the means: the five Gemma-2 models with Bulgarian only, and Qwen2.5-0.5B and 3B (32 other windows).
- The Ukrainian values differ from the main table, because the windows differ.

## Recount

An agent without context gets the definitions, not the results, and recomputes from the score files: all leave-one-out values, all means of M12, both splits of S1, all means of S11, and 10 random cells. Differences are reported in `AUDIT.md`.
