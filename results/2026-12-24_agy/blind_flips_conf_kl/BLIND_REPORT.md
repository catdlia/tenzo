# Blind Independent Recounts: Top-1 Flips, Confidence Adjustment, and KL in Nats

Descriptive blind recounts computed from pinned raw archives before opening `PLAN.md`, `flips/effects.csv`, or `results/2026-12-25_ds/conf_sens_kl/`. No rules or verdicts applied.

## Sources
- `claude/2026-12-22-bits @ 817032ca`: `results/2026-12-22_support/data`, `results/2026-12-22_bits/data`, `wq_siblings`, `wq_da13`
- `63f12980`: `results/2026-12-24_agy/da20` (Llama-3.1-8B, PLLuM, Krikri)
- `f3c836d6`: `results/2026-12-24_agy/da21` (Qwen3-8B, DE, FR; CoT-SFT)
- `4c92d71e`: `results/2026-12-22_req/core_da16/measure/main` (Llama-3.2-1B controlled runs + `_wq`)

## Implementation & Controls
- `recount_flips.py`: stdlib + `numpy` only (`B = 10000`, `seed = 20270101`, 32 windows). `--selftest: PASS`. Writes `flips_recount.csv` (30 rows) and `flips_recount.json`.
- `recount_conf_kl.py`: stdlib + `numpy` only (`B = 10000`, `seed = 20270102`, 32 windows). `--selftest: PASS`. Writes `table_a_conf_recount.csv` (23 rows), `table_b_kl_nats_recount.csv` (408 rows), and `conf_kl_recount.json`.
- Mandatory NTREX cache `delta16` confidence-adjusted controls:
  - `4B`: `0.146627` (expected `0.147`) — PASS
  - `9B`: `0.374852` (expected `0.375`) — PASS
  - `Mistral-7B (bielik/leolm)`: `0.773286` (expected `0.773`) — PASS

## Notable Missing Data & Caveats
- `mistral_occiglot` (cache NTREX & WMT24++): no `tokens_summary.csv` / `p2_sum` (`no_data` for confidence adjustment).
- `llama2` (cache WMT24++): no `tokens_summary.csv` / `p2_sum` (`no_data` for confidence adjustment); NTREX cache borrows identical-window `p2_sum` from `wq_da13`.
- `da20` (`krikri-8b`): extended vocabulary, so per-token `sum p^2` is not directly comparable; both per-token and same-text `half_log2_ratio` rows are reported.
- Table B (`kl_nats`): base weights are absent for 4B and Llama-2-7B; `mistral_occiglot` has no weights run; 4B NTREX cache includes both `gemma-3-4b-it` and `gemma-3-4b-pt`.
- `da16_controlled_1b` confidence adjustment reduces point effects substantially (cache NTREX `0.455 -> 0.281`, cache WMT24++ `0.479 -> 0.320`, weights NTREX `0.353 -> 0.178`).
