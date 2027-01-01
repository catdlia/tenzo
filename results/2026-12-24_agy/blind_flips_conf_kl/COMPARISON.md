# Post-Unblinding Comparison: Flips, Confidence Adjustment, and KL in Nats

Frozen blind snapshot (Commit 1, untouched): `9c0b1908085b569a286ec5f8f7b1466f34427837` (see `BLIND_REPORT.md` and `blind_sha256sums.txt`).

Compared against:
- `core` top-1 flips: `817032ca:results/2026-12-22_support/flips/effects.csv` (196 rows, 28 groups; confirmed unchanged in `928ebf26`).
- `ds` confidence adjustment & KL in nats: `e8940a00:results/2026-12-25_ds/conf_sens_kl/{table_a_confidence_adjustment.csv,table_b_kl_nats.csv}`.

Script & structured output: `compare_unblind.py`, `comparison.json` (run under `MemoryMax=2G`). No frozen blind outputs were modified.

## Summary

All overlapping point estimates agree to rounding (`effects.csv`, 3 decimals) or floating-point precision (`ds` tables, `<= 4.69e-10`). Every apparent discrepancy reflects either bootstrap RNG seed variance (`B=10000`) or explicit source/scope differences documented below.

## 1. Top-1 Flips (`817032ca:results/2026-12-22_support/flips/effects.csv`)

- **Coverage**: `28/28` core groups matched, `0` unmapped, `84/84` mean/ratio cells matched (`unit`/`term` in `{(token, mean), (text, mean), (both, ratio)}`).
  - Note on key aliases in `effects.csv`: `"Mistral-7B, second German"` maps to `mistral_occiglot`; weights rows use `"u16"`/`"u8"` in `effects.csv` (vs `"w16"`/`"w8"` in blind outputs).
- **Point estimates**: `max_pt_diff = 0.000495` (pure 3-decimal rounding).
- **Placebo estimates**: `max_pl_diff = 0.000492`; all placebo pairs match exactly. For `llama2 cache wmt24pp` (`u16`, `u8`), both sources have no placebo (`nan` in `effects.csv`, `null` in blind recount).
- **95% bootstrap CIs** (`B=10000`, different RNG seeds): `max_ci_diff = 0.0458`. The two cells exceeding `0.03` pp are both within normal Monte Carlo spread (checked over 20 independent seeds of `B=10000`):
  - `cache 4b ntrex u8 text mean`: core `[3.198, 4.994]`, blind `[3.219, 5.027]` (diffs `+0.021`, `+0.033`; 20-seed SD: lo `0.0111`, hi `0.0108`).
  - `weights mistral_leolm_da13 ntrex w8 text mean`: core `[36.368, 41.957]`, blind `[36.386, 42.003]` (diffs `+0.018`, `+0.046`; 20-seed SD: lo `0.0289`, hi `0.0371`).
- **Blind-only sensitivity groups**: `weights mistral_leolm_wqsib ntrex w16` and `w8` (2 groups, not in `effects.csv`).

## 2. Table A — Confidence Adjustment (`e8940a00:results/2026-12-25_ds/conf_sens_kl/table_a_confidence_adjustment.csv`, 24 rows)

- **Directly matched blind `delta16` rows** (`17` raw, `14` adjusted):
  - `max_raw_diff = 2.998e-12`, `max_adj_diff = 4.699e-13`, `max_ci_diff = 0.00337`.
- **Source difference recovered & cross-checked** (`3` rows): blind Run 1 stopped at `tokens_summary.csv` / `wq_da13` and marked `p2` missing (`no_data`), whereas `ds` recovered per-window `scheme=fp` `p2_sum` from raw cache CSVs (`{corpus}_{lang}.csv`) in `817032ca:results/2026-12-22_support/data/`. Recomputing via `recount_conf_kl.eval_conf_pair` in `compare_unblind.py` confirms `n_fp == n_u` for all 32 windows and matches `ds` to `1e-13`:
  - `mistral-occiglot cache ntrex`: `0.875066 -> 0.684243` (`raw_diff = 1.66e-13`, `adj_diff = 2.02e-13`, `max_ci_diff = 0.00337`).
  - `mistral-occiglot cache wmt24pp`: `0.760367 -> 0.589328` (`raw_diff = 1.92e-13`, `adj_diff = 1.17e-13`, `max_ci_diff = 0.00357`).
  - `llama2 cache wmt24pp`: `0.317481 -> 0.197524` (`raw_diff = 5.18e-14`, `adj_diff = 8.10e-15`, `max_ci_diff = 0.00041`).
- **Measure difference cross-checked** (`4` rows): blind Run 1 used `half_log2_ratio` for `da20` and `da21`, whereas `ds` used `delta16`. Recomputing with `delta16` in `compare_unblind.py` matches `ds` to `1e-13`:
  - `da20 cache ntrex`: `0.641187 -> 0.555619` (`raw_diff = 4.95e-13`, `adj_diff = 9.13e-14`, `max_ci_diff = 0.00038`; blind `half_log2_ratio` was `0.597695 -> 0.512128`).
  - `da20 cache wmt24pp`: `0.533263 -> 0.486186` (`raw_diff = 2.61e-13`, `adj_diff = 2.02e-13`, `max_ci_diff = 0.00158`; blind `half_log2_ratio` was `0.529811 -> 0.482735`).
  - `da21 cache ntrex`: `0.634080 -> 0.493255` (`raw_diff = 3.10e-13`, `adj_diff = 2.51e-13`, `max_ci_diff = 0.00215`; blind `half_log2_ratio` was `0.702635 -> 0.561810`).
  - `da21 cache wmt24pp`: `0.694978 -> 0.565581` (`raw_diff = 4.72e-13`, `adj_diff = 1.47e-13`, `max_ci_diff = 0.00241`; blind `half_log2_ratio` was `0.755658 -> 0.626261`).
- **Extra/omitted rows**: `ds` includes `3` explicit missing-data rows (`mistral-occiglot`, `da20`, `da21` weights NTREX) omitted from the blind Table A CSV; blind Table A includes `2` exploratory `da20_pllum_krikri_sametext` rows not in `ds`.

## 3. Table B — KL in Nats (`e8940a00:results/2026-12-25_ds/conf_sens_kl/table_b_kl_nats.csv`, 468 rows)

- **Matched rows**: `402/402` overlapping numeric rows match:
  - `max_kl_per_token_diff = 4.008e-12`
  - `max_kl_per_100en_diff = 4.687e-10`
- **Row-set differences** (blind total `408` = `402 + 6`; `ds` total `468` = `402 + 12 + 54` missing-data rows):
  - `6` blind-only rows: `gemma-3-4b-pt` on `4b cache ntrex` (`u16`, `u8` × `ukr`, `bul`, `eng`); `ds` included only `gemma-3-4b-it` as the `4b` base.
  - `12` `ds`-only numeric rows: `bielik-7b` and `mistral-7b` repeated under `mistral-occiglot weights ntrex` (`u16`, `u8` × `pol`, `deu`, `eng`; `occiglot-7b` itself has no weights data).
