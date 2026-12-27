# D-A10 independent recount: llama.cpp KV cache q4_0 / q4_0_norot vs simulator

Data at `claude/2026-12-22-bits` @ `7f46b64b`:
- engine KV: `results/2026-12-22_support/da10/kv/<model>.cuda/ntrexkv_<lang>.csv`
  (6 models, 32 NTREX windows × 8 languages, `q4_0` and `q4_0_norot`; all six `meta.json` gates pass);
- simulator `delta_cache(u16)`: `results/2026-12-22_support/data/<model>.*/windows.csv`
  (`tinyllama-1.1b.fp32`, the other five `.legacy32`);
- equal-noise control: `results/2026-12-22_support/iso/<model>.*/ntrexiso_<lang>.csv`.

Own code: `recount_da10.py` (no imports of `bits_da10.py` / `bits_analyze.py` / `bits_support.py` /
`bits_gguf.py`; all loading, delta interpolation, bootstrap, correlation and verdict are implemented here).
Core `da10.json` was opened only after these numbers were produced.
Rule: `results/2026-12-24_agy/PLAN_DA10.md` @ `73f51d2e`. Bootstrap: window draws `default_rng(0)`, two
`draws()` calls, second uses 10 000 draws of 32 windows; family/model resample `default_rng(6)`, 10 000 draws;
same samples as `bits_gguf`.

## Results

Model order (alphabetical): falcon3-3b, gemma-2-2b-it, granite-3.3-2b, phi-4-mini, salamandra-2b, tinyllama-1.1b.

| Scheme | r [95 %] | r by model | Spearman by model | r different windows | Verdict |
|---|---:|---|---|---:|---|
| **q4_0** | **+0.990371 [+0.925623, +0.993529]** | 0.998191, 0.996597, 0.995989, 0.988926, 0.993018, 0.969502 | 0.964286, 1.0, 1.0, 0.964286, 0.964286, 0.892857 | 0.945922 | **підтверджено** |
| **q4_0_norot** | **+0.759189 [+0.341977, +0.976501]** | 0.996998, 0.968000, 0.861654, 0.980938, 0.971876, −0.224334 | 0.964286, 0.964286, 0.964286, 0.928571, 0.964286, 0.0 | 0.737053 | **невизначено** |

Rule checks:
- q4_0: hi 0.9935 not < 0.5; lo 0.9256 > 0.5; Spearman > 0 in 6/6; cross 0.9459 > 0.5 → confirmed.
- q4_0_norot: hi 0.9765 not < 0.5; lo 0.3420 not > 0.5 (and TinyLlama Spearman 0.0) → undetermined.

Combined statement (required when verdicts differ): with the default Hadamard rotation `q4_0` reproduces the
simulator's language order; without rotation (`LLAMA_ATTN_ROT_DISABLE=1`) agreement is not established by the
recorded rule. (This is not a new independent proof for q4_0: the simulator already contains rotated q4_0.)

## Equal-noise control (iso)

`r_noise_cache` (equal noise vs cache, same for both schemes): point +0.402243, 95 % [−0.012661, +0.756814],
by model 0.960597, 0.640031, 0.450369, 0.067391, 0.796703, −0.501634.

| Scheme | r(engine, cache) − r(noise, cache) [95 %] | r(engine, noise) point [95 %] |
|---|---:|---:|
| q4_0 | +0.588128 [+0.231727, +0.963955] | +0.377788 [−0.050094, +0.747495] |
| q4_0_norot | +0.356946 [+0.155077, +0.604887] | +0.653473 [+0.323012, +0.858606] |

For q4_0 the engine-vs-cache correlation is above equal-noise sensitivity (lower bound of the difference > 0);
for q4_0_norot the difference lower bound is also > 0, but the primary rule remains undetermined because lo ≤ 0.5.

## Comparison with core `results/2026-12-22_support/da10/da10.json @7f46b64b`

After producing our own numbers: 0 differences to machine precision for all requested fields — `order`
(point/lo/hi/by_model/spearman), `r_different_windows`, `verdict`, `r_noise_cache`,
`r_engine_minus_r_noise`; model order and gates match. Core's additional descriptive fields
(`r_without_language_means`, `r_without_one_model`, `r_without_one_language`, `levels`, `slope_beside`,
`secondary.by_scheme_vs_cache`) were not part of this recount request.
