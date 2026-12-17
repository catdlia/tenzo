# Coordinator verification of the 2026-12-17 run (`agent2/2026-12-17@64dc516`)

Checked on 2026-12-17 from the committed files. No model was run.

## Passed

- **Branch hygiene.** 14 commits `6a1ef22..64dc516`, pushed (`origin` = `64dc516`). No AI attribution, no excluded files, no file > 5 MB.
- **Pre-registration before data.**
  - H4: plan `f1cad3c` (02:48), results `ce0c68e` (05:39).
  - H3: plan `9045c80` (05:40), results `b162b00` (06:17).
  - H2-fi: plan `25d6227` (06:17), results `7159059` (07:24).
- **Coordinator code committed unchanged.** `kv_ptq.py`, `test_kv_ptq_head_dim.py` and `kv_eval_lib.py` in `fee0246` have the same sha256 as the files the coordinator tested on 2026-12-02. The 4-window golden S3+s4r32 regression is byte-identical (`L0/golden_regression.log`).
- **H3 (T51).**
  - `analyze_pareto_bits.py` with the committed V-bits scores reproduces `H3/pareto_bits_disparity.csv` byte for byte.
  - Recomputed paired difference S13 − S3V4 (same 4.04 bits): +0.737 [+0.450, +1.015] pp, P(≤0) = 0.
  - Pooled R: S3V2 +1.09, S3V3 +0.58, S3V4 +0.50, S13 +1.23, C240 +0.35.
- **H2-fi.** All four responses rerun on 10 non-EN languages reproduce `H2/regression/*.csv` byte for byte.
- **H4.** κ_UK = 2.224 < 2.5, so the pre-registered verdict is "uninformative control", as reported. ratio_lt4 = 3.63 [3.01, 4.52].
- **C++ patch.** `42e4076` touches only the help string and comment in `src/main_inference.cpp` and `src/runtime/TenzoEngine.h`; G6 and PPL4 logs are attached.
- **Figures and tables.** `build_paper_figures.sh --strict`: 18/18 ok, 0 failures.

## Fixed here (uncommitted, owner commits)

- **Bootstrap stream shift on NTREX.** `analyze_matched_difficulty.py` and `analyze_disparity_decomposition.py` draw all bootstrap indices from one seeded stream across corpora. Adding `smollm2` (FLORES-32) and `fi` (FLORES-11) earlier in the stream shifted the NTREX resamples.
  - Point estimates are unchanged.
  - NTREX CI bounds moved by ≤ 0.02 (ratios) and ≤ 0.5 nats (decomposition).
  - The text now quotes the regenerated CSVs: BitNet NTREX ratio (b < 4) 4.77 [4.06, 5.63]; cross-model difference +3.30 [+2.62, +4.12] (b < 4) and +3.28 [+2.56, +4.22] (all bins); BitNet NTREX fragility +163.2 [+144.7, +185.1] (point 163.245, previously rounded to 163.3); EuroLLM NTREX fragility +27.4 [+18.5, +36.2].
  - Files: `results/paper/claims.md`, `paper/results_draft.md`, `paper/draft_v1.md`, and the coordinator `matched_difficulty.md` and `decomposition.md`.
  - **For future additions:** seed the bootstrap per corpus so adding a model or language cannot move other corpora's intervals.

## Notes for the paper (exploratory, not pre-registered)

- **Four models on FLORES-32 (UK, S3+s4r32, b < 4).**

  | Model | κ_UK | ratio_lt4 |
  |---|---|---|
  | EuroLLM | 1.27 | 1.60 |
  | Qwen | 1.94 | 1.79 |
  | SmolLM2 (full precision) | 2.22 | 3.63 |
  | BitNet (ternary) | 2.89 | 7.49 |

  - Per-token fragility rises with κ across all four models (n = 4).
  - The SmolLM2 − EuroLLM difference is +2.03 [+1.14, +2.93].
  - A full-precision model that knows Ukrainian poorly is therefore clearly fragile too. Ternary weights are not necessary for the effect. Whether they amplify it cannot be separated, because BitNet also has the highest κ.
- **EuroLLM verdict is sensitive to one language.** With `fi` added, EuroLLM moves from "collinear" to "competence" on R and `ratio_lt4`. For `ratio_lt4` the lower CI bound of β_logκ is +0.09. Report it as weak.
- **`claude/REPO_HYGIENE.md`** is a coordinator document outside this repository. Its branch-consolidation plan is with the owner.
