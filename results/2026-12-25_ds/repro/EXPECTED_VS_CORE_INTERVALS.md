# `release/expected_numbers.json`: CI-межі проти `core_intervals.json` і закритих bits JSON

Дата: 2026-12-26. Гілка: `agent2/2026-12-25-ds`. Скрипт: `results/2026-12-25_ds/repro/audit_expected_vs_core_intervals.py` (read-only `git show`).

- `release/expected_numbers.json`: `origin/agent2/2026-12-24-agy` @ `916f86c66f912bec529ba259c4a430a368e4add4` (`G2_lo` 0.539→0.550 у `5a134e4a`; `V1_lo` 0.644→0.654 і `E7_nt_lo` 0.324→0.323 у `916f86c6`).
- `results/paper/core_intervals.json`: `origin/claude/2026-12-22-paper` @ `e6c4b9bf7fcd7c88a9446cb4d54916eba7fb8844` (core commit `8b8fc5e7`).
- закриті bits JSON: `origin/claude/2026-12-22-bits` @ `0e853668d69373932c41fe730c99e1a544152a85` (`results/2026-12-22_support/*.json`; дані D-A9/16–21 не відкривалися).

## Підсумок

- Перевірено CI-меж (`_lo`/`_hi`) у `expected_numbers.json`: **23** (мапляться на core_intervals/закриті bits JSON: 14; без відповідника там: 9).
- З них **OK (у межах 3-знакового округлення): 14**; проблемних: **0**.
- Усі 14 маплених CI-меж тепер OK, зокрема `G2_lo` (0.550), `V1_lo` (0.654) і `E7_nt_lo` (0.323) — останні дві оновлено на `agent2/2026-12-24-agy` @ `916f86c6`; статусів «ВІДСТАЄ»/«РОЗБІЖНІСТЬ» немає.
- `core_intervals.json` і закриті bits JSON узгоджені між собою в усіх 14 маплених межах.

## 1. Усі CI-межі, що мапляться на `core_intervals.json` / закриті bits JSON

Статус: `OK` = |expected − authoritative| ≤ 0.0005 (правильне 3-знакове округлення); `РОЗБІЖНІСТЬ ОКРУГЛЕННЯ` = в межах `tol`, але не те 3-знакове округлення; `ВІДСТАЄ (поза tol)` = виходить за `tol`.

| ID | Що це | expected (tol) | authoritative | звідки | diff | до 3 знаків | Статус |
|---|---|---|---|---|---|---|---|
| `A12_st_l` | D-A11 reverse EN same text (lo) | 0.449 (±0.008) | 0.448586301 | `direction.json` / same_text / surcharge_when_english_is_the_translation / lo / core `English is the translation, same text/lo` | +0.000414 | 0.449 | **OK** |
| `A12_st_h` | D-A11 reverse EN same text (hi) | 0.727 (±0.008) | 0.726516193 | `direction.json` / same_text / surcharge_when_english_is_the_translation / hi / core `English is the translation, same text/hi` | +0.000484 | 0.727 | **OK** |
| `A12_pt_l` | D-A11 reverse EN per token (lo) | 0.241 (±0.008) | 0.240821818 | `direction.json` / per_token / surcharge_when_english_is_the_translation / lo / core `English is the translation, per token/lo` | +0.000178 | 0.241 | **OK** |
| `A12_pt_h` | D-A11 reverse EN per token (hi) | 0.415 (±0.008) | 0.414785670 | `direction.json` / per_token / surcharge_when_english_is_the_translation / hi / core `English is the translation, per token/hi` | +0.000214 | 0.415 | **OK** |
| `V1_lo` | Sim weights vs cache r (lo) | 0.654 (±0.006) | 0.654475401 | `weights.json` / order / lo / core `order, our grid/lo` | -0.000475 | 0.654 | **OK** |
| `V1_hi` | Sim weights vs cache r (hi) | 0.972 (±0.006) | 0.971536929 | `weights.json` / order / hi / core `order, our grid/hi` | +0.000463 | 0.972 | **OK** |
| `G2_lo` | D-A7 Q4_K_M r (lo) | 0.55 (±0.008) | 0.550447390 | `gguf.json` / order / lo / core `order, Q4_K_M/lo` | -0.000447 | 0.550 | **OK** |
| `G2_hi` | D-A7 Q4_K_M r (hi) | 0.934 (±0.008) | 0.934070471 | `gguf.json` / order / hi / core `order, Q4_K_M/hi` | -0.000070 | 0.934 | **OK** |
| `E7_nt_lo` | D2 NTREX 9 pairs DiD (lo) | 0.323 (±0.008) | 0.323249667 | `d2_beside.json` / ntrex \| all / did / lo | -0.000250 | 0.323 | **OK** |
| `E7_nt_hi` | D2 NTREX 9 pairs DiD (hi) | 0.806 (±0.008) | 0.805500710 | `d2_beside.json` / ntrex \| all / did / hi | +0.000499 | 0.806 | **OK** |
| `E16_lo` | Siblings 7B weights NTREX (lo) | 0.787 (±0.006) | 0.786824956 | `weights_siblings_7b.json` / mean / lo | +0.000175 | 0.787 | **OK** |
| `E16_hi` | Siblings 7B weights NTREX (hi) | 0.901 (±0.006) | 0.900697198 | `weights_siblings_7b.json` / mean / hi | +0.000303 | 0.901 | **OK** |
| `E17_dlo` | 7B weights effect-minus-largest (lo) | 0.305 (±0.006) | 0.305387589 | `weights_control_7b.json` / effect - largest contrast / lo | -0.000388 | 0.305 | **OK** |
| `E17_dhi` | 7B weights effect-minus-largest (hi) | 0.422 (±0.006) | 0.422140826 | `weights_control_7b.json` / effect - largest contrast / hi | -0.000141 | 0.422 | **OK** |

### Що саме ще відстає

- **Немає** — усі 14 маплених меж OK (V1_lo 0.654 = 0.654475, E7_nt_lo 0.323 = 0.323250, G2_lo 0.550 = 0.550447).

## 2. Межі `expected_numbers.json`, які не мапляться на `core_intervals.json`/закриті bits JSON

Це `A1`/`A2`/`A3`/`A5` (пул A, paper raw windows) і `G10_uk`: у `core_intervals.json` їх немає (core бере лише 15 інтервалів із закритих bits JSON), а закриті support JSON не містять таких полів; вони рахуються release-кодом (`section_ab.py`, `section_cd.py`) зі вбудованих сирих вікон, тому в цей diff не входять.

| ID | Що це | expected (tol) |
|---|---|---|
| `A1_lo` | Same text total, 7-lang mean (lo) | 0.528 (±0.005) |
| `A1_hi` | Same text total, 7-lang mean (hi) | 0.751 (±0.005) |
| `A2_lo` | Token parity part (lo) | 0.388 (±0.005) |
| `A2_hi` | Token parity part (hi) | 0.553 (±0.005) |
| `A3_lo` | Rest beyond tokens (lo) | 0.085 (±0.005) |
| `A3_hi` | Rest beyond tokens (hi) | 0.268 (±0.005) |
| `A5_tlo` | Ukrainian rest t-interval (lo) | -0.004 (±0.003) |
| `A5_thi` | Ukrainian rest t-interval (hi) | 0.269 (±0.003) |
| `G10_uk` | D-A7 without UK lower bound | 0.42 (±0.02) |

## 2b. Чернетка `expected_numbers_v7_additions.json`: усі 94 записи

Файл: `expected_numbers_v7_additions.json` (коміт `a8b10a5e`, 94 записи: E7 5, E22 23, E23 8, E24 16, E25 17, E27 25). Звірено всі 94 проти закритих bits JSON @ `0e853668` (джерела: `d2_eleven.json`, `da13_cache.json`, `da13_weights.json`, `da14_control.json`, `da12_q4km.json`) і, де є перетин, проти `core_intervals.json` @ `6116f648`.

- **Результат: 94/94 OK**.
- Перетин із `core_intervals.json` (6 записів чернетки, що прямо містять інтервал core): `E7_nt` OK; `E7_nt_lo` OK; `E7_nt_hi` OK; `E22_c_nt_pl` OK; `E23_own_nt` OK (знак інвертовано: core зберігає протилежний, як у main_8); `E23_own_wm` OK (знак інвертовано: core зберігає протилежний, як у main_8).
- Решта 88 записів — із закритих JSON поза 15 інтервалами `core_intervals.json`; усі вони збігаються зі своїми джерелами.

| ID | expected | authoritative | diff | статус | джерело |
|---|---|---|---|---|---|
| `E7_nt` | 0.526 | 0.525978 | +0.000022 | **OK** | d2_eleven.json / eleven_pairs / did / point |
| `E7_nt_lo` | 0.34 | 0.340368 | -0.000368 | **OK** | d2_eleven.json / eleven_pairs / did / lo (core_intervals: base-adapted pairs, NTREX, 11 / lo) |
| `E7_nt_hi` | 0.737 | 0.736921 | +0.000079 | **OK** | d2_eleven.json / eleven_pairs / did / hi (core_intervals: base-adapted pairs, NTREX, 11 / hi) |
| `E7_nt_dr` | 0.311 | 0.311239 | -0.000239 | **OK** | d2_eleven.json / eleven_pairs / drop / point |
| `E7_nt_n` | 11 | 11.000000 | +0.000000 | **OK** | d2_eleven.json / eleven_pairs / pairs |
| `E22_c_nt` | 0.352 | 0.352104 | -0.000104 | **OK** | da13_cache.json / ntrex \| llama2 / per_token / mean / point |
| `E22_c_nt_lo` | 0.302 | 0.301877 | +0.000123 | **OK** | da13_cache.json / ntrex \| llama2 / per_token / mean / lo |
| `E22_c_nt_hi` | 0.408 | 0.407600 | +0.000400 | **OK** | da13_cache.json / ntrex \| llama2 / per_token / mean / hi |
| `E22_c_nt_pl` | 0.143 | 0.143428 | -0.000428 | **OK** | da13_cache.json / ntrex \| llama2 / per_token / pol / point |
| `E22_c_nt_de` | 0.561 | 0.560780 | +0.000220 | **OK** | da13_cache.json / ntrex \| llama2 / per_token / deu / point |
| `E22_c_wm` | 0.317 | 0.317481 | -0.000481 | **OK** | da13_cache.json / wmt24pp \| llama2 / per_token / mean / point |
| `E22_c_wm_lo` | 0.274 | 0.274423 | -0.000423 | **OK** | da13_cache.json / wmt24pp \| llama2 / per_token / mean / lo |
| `E22_c_wm_hi` | 0.361 | 0.361119 | -0.000119 | **OK** | da13_cache.json / wmt24pp \| llama2 / per_token / mean / hi |
| `E22_c_wm_pl` | 0.268 | 0.267720 | +0.000280 | **OK** | da13_cache.json / wmt24pp \| llama2 / per_token / pol / point |
| `E22_c_wm_de` | 0.367 | 0.367243 | -0.000243 | **OK** | da13_cache.json / wmt24pp \| llama2 / per_token / deu / point |
| `E22_v_nt` | undetermined | undetermined | — | **OK** | da13_cache.json / ntrex \| llama2 / verdict |
| `E22_v_wm` | REPEATED | REPEATED | — | **OK** | da13_cache.json / wmt24pp \| llama2 / verdict |
| `E22_w_nt` | 0.3 | 0.300162 | -0.000162 | **OK** | da13_weights.json / ntrex \| llama2 / per_token / mean / point |
| `E22_w_nt_lo` | 0.268 | 0.268047 | -0.000047 | **OK** | da13_weights.json / ntrex \| llama2 / per_token / mean / lo |
| `E22_w_nt_hi` | 0.329 | 0.328983 | +0.000017 | **OK** | da13_weights.json / ntrex \| llama2 / per_token / mean / hi |
| `E22_w_nt_pl` | 0.21 | 0.209899 | +0.000101 | **OK** | da13_weights.json / ntrex \| llama2 / per_token / pol / point |
| `E22_w_nt_de` | 0.39 | 0.390425 | -0.000425 | **OK** | da13_weights.json / ntrex \| llama2 / per_token / deu / point |
| `E22_v_w_nt` | REPEATED | REPEATED | — | **OK** | da13_weights.json / ntrex \| llama2 / verdict |
| `E22_unt_ces` | -0.413 | -0.413454 | +0.000454 | **OK** | da13_cache.json / ntrex \| llama2 / untaught / ces / point |
| `E22_unt_bul` | -0.411 | -0.410749 | -0.000251 | **OK** | da13_cache.json / ntrex \| llama2 / untaught / bul / point |
| `E22_unt_ukr` | -0.42 | -0.420469 | +0.000469 | **OK** | da13_cache.json / ntrex \| llama2 / untaught / ukr / point |
| `E22_unt_tur` | -0.167 | -0.166688 | -0.000312 | **OK** | da13_cache.json / ntrex \| llama2 / untaught / tur / point |
| `E22_unt_ell` | -0.087 | -0.086592 | -0.000408 | **OK** | da13_cache.json / ntrex \| llama2 / untaught / ell / point |
| `E23_own_nt` | -0.057 | -0.056659 | -0.000341 | **OK** | da13_cache.json / ntrex \| llama2 / against_base / own_language_cheaper / point (core_intervals has opposite sign) |
| `E23_own_wm` | -0.091 | -0.091120 | +0.000120 | **OK** | da13_cache.json / wmt24pp \| llama2 / against_base / own_language_cheaper / point (core_intervals has opposite sign) |
| `E23_rise_nt` | 0.46 | 0.459900 | +0.000100 | **OK** | da13_cache.json / ntrex \| llama2 / against_base / same_language_dearer_in_the_sibling / point |
| `E23_rise_wm` | 0.441 | 0.440821 | +0.000179 | **OK** | da13_cache.json / wmt24pp \| llama2 / against_base / same_language_dearer_in_the_sibling / point |
| `E23_ab_de_nt` | 0.403 | 0.402979 | +0.000021 | **OK** | da13_cache.json / ntrex \| llama2 / against_base / deu / point |
| `E23_ab_pl_nt` | 0.105 | 0.104718 | +0.000282 | **OK** | da13_cache.json / ntrex \| llama2 / against_base / pol / point |
| `E23_ab_de_wm` | 0.271 | 0.270638 | +0.000362 | **OK** | da13_cache.json / wmt24pp \| llama2 / against_base / deu / point |
| `E23_ab_pl_wm` | 0.145 | 0.144532 | +0.000468 | **OK** | da13_cache.json / wmt24pp \| llama2 / against_base / pol / point |
| `E24_n` | 0.875 | 0.875066 | -0.000066 | **OK** | da14_control.json / ntrex / polish_against_occiglot / mean / point |
| `E24_n_lo` | 0.806 | 0.805811 | +0.000189 | **OK** | da14_control.json / ntrex / polish_against_occiglot / mean / lo |
| `E24_n_hi` | 0.952 | 0.952403 | -0.000403 | **OK** | da14_control.json / ntrex / polish_against_occiglot / mean / hi |
| `E24_two_n` | -0.133 | -0.132692 | -0.000308 | **OK** | da14_control.json / ntrex / two_german_models / point |
| `E24_share_n` | -0.132 | -0.131670 | -0.000330 | **OK** | da14_control.json / ntrex / share_of_the_effect |
| `E24_wo_pol_n` | -0.316 | -0.316071 | +0.000071 | **OK** | da14_control.json / ntrex / without_english / two German / pol / point |
| `E24_wo_de_n` | -0.019 | -0.019324 | +0.000324 | **OK** | da14_control.json / ntrex / without_english / two German / deu / point |
| `E24_w` | 0.76 | 0.760367 | -0.000367 | **OK** | da14_control.json / wmt24pp / polish_against_occiglot / mean / point |
| `E24_w_lo` | 0.702 | 0.702396 | -0.000396 | **OK** | da14_control.json / wmt24pp / polish_against_occiglot / mean / lo |
| `E24_w_hi` | 0.82 | 0.819760 | +0.000240 | **OK** | da14_control.json / wmt24pp / polish_against_occiglot / mean / hi |
| `E24_two_w` | -0.159 | -0.159426 | +0.000426 | **OK** | da14_control.json / wmt24pp / two_german_models / point |
| `E24_share_w` | -0.173 | -0.173328 | +0.000328 | **OK** | da14_control.json / wmt24pp / share_of_the_effect |
| `E24_wo_pol_w` | -0.399 | -0.398510 | -0.000490 | **OK** | da14_control.json / wmt24pp / without_english / two German / pol / point |
| `E24_wo_de_w` | -0.042 | -0.041711 | -0.000289 | **OK** | da14_control.json / wmt24pp / without_english / two German / deu / point |
| `E24_v` | REPEATED | REPEATED | — | **OK** | da14_control.json / ntrex / direction |
| `E24_size` | small | small | — | **OK** | da14_control.json / ntrex / size |
| `E25_c_n_bp` | 1.207 | 1.206528 | +0.000472 | **OK** | da13_cache.json / ntrex \| mistral bul/pol / same_text / mean / point |
| `E25_c_n_bp_lo` | 1.135 | 1.135461 | -0.000461 | **OK** | da13_cache.json / ntrex \| mistral bul/pol / same_text / mean / lo |
| `E25_c_n_bp_hi` | 1.274 | 1.273554 | +0.000446 | **OK** | da13_cache.json / ntrex \| mistral bul/pol / same_text / mean / hi |
| `E25_c_n_bd` | 0.874 | 0.874110 | -0.000110 | **OK** | da13_cache.json / ntrex \| mistral bul/deu / same_text / mean / point |
| `E25_c_n_bd_lo` | 0.813 | 0.812701 | +0.000299 | **OK** | da13_cache.json / ntrex \| mistral bul/deu / same_text / mean / lo |
| `E25_c_n_bd_hi` | 0.941 | 0.941092 | -0.000092 | **OK** | da13_cache.json / ntrex \| mistral bul/deu / same_text / mean / hi |
| `E25_c_w_bp` | 1.185 | 1.184659 | +0.000341 | **OK** | da13_cache.json / wmt24pp \| mistral bul/pol / same_text / mean / point |
| `E25_c_w_bp_lo` | 1.135 | 1.135156 | -0.000156 | **OK** | da13_cache.json / wmt24pp \| mistral bul/pol / same_text / mean / lo |
| `E25_c_w_bp_hi` | 1.232 | 1.231612 | +0.000388 | **OK** | da13_cache.json / wmt24pp \| mistral bul/pol / same_text / mean / hi |
| `E25_c_w_bd` | 0.81 | 0.809820 | +0.000180 | **OK** | da13_cache.json / wmt24pp \| mistral bul/deu / same_text / mean / point |
| `E25_c_w_bd_lo` | 0.741 | 0.741415 | -0.000415 | **OK** | da13_cache.json / wmt24pp \| mistral bul/deu / same_text / mean / lo |
| `E25_c_w_bd_hi` | 0.88 | 0.880354 | -0.000354 | **OK** | da13_cache.json / wmt24pp \| mistral bul/deu / same_text / mean / hi |
| `E25_w_n_bp` | 1.16 | 1.160151 | -0.000151 | **OK** | da13_weights.json / ntrex \| mistral bul/pol / same_text / mean / point |
| `E25_w_n_bd` | 0.8 | 0.800306 | -0.000306 | **OK** | da13_weights.json / ntrex \| mistral bul/deu / same_text / mean / point |
| `E25_tok_nt` | 0.284 | 0.283986 | +0.000014 | **OK** | da13_cache.json / ntrex \| mistral bul/pol / tokens_bits / bul |
| `E25_tok_wm` | 0.31 | 0.309603 | +0.000397 | **OK** | da13_cache.json / wmt24pp \| mistral bul/pol / tokens_bits / bul |
| `E25_v` | consistent | consistent | — | **OK** | da13_cache.json / ntrex \| third language on Mistral / verdict |
| `E27_4b` | 0.175 | 0.174531 | +0.000469 | **OK** | da12_q4km.json / pairs / 4b / mean / point |
| `E27_4b_lo` | 0.148 | 0.148046 | -0.000046 | **OK** | da12_q4km.json / pairs / 4b / mean / lo |
| `E27_4b_hi` | 0.202 | 0.202052 | -0.000052 | **OK** | da12_q4km.json / pairs / 4b / mean / hi |
| `E27_4b_first` | 0.182 | 0.182057 | -0.000057 | **OK** | da12_q4km.json / pairs / 4b / first / point |
| `E27_4b_second` | 0.167 | 0.167006 | -0.000006 | **OK** | da12_q4km.json / pairs / 4b / second / point |
| `E27_4b_pl` | 0.028 | 0.028236 | -0.000236 | **OK** | da12_q4km.json / pairs / 4b / placebo_max |
| `E27_4b_bpw` | 5.117 | 5.117417 | -0.000417 | **OK** | da12_q4km.json / pairs / 4b / bpw |
| `E27_9b` | 0.414 | 0.413535 | +0.000465 | **OK** | da12_q4km.json / pairs / 9b / mean / point |
| `E27_9b_lo` | 0.367 | 0.366837 | +0.000163 | **OK** | da12_q4km.json / pairs / 9b / mean / lo |
| `E27_9b_hi` | 0.458 | 0.458426 | -0.000426 | **OK** | da12_q4km.json / pairs / 9b / mean / hi |
| `E27_9b_first` | 0.426 | 0.426185 | -0.000185 | **OK** | da12_q4km.json / pairs / 9b / first / point |
| `E27_9b_second` | 0.401 | 0.400885 | +0.000115 | **OK** | da12_q4km.json / pairs / 9b / second / point |
| `E27_9b_pl` | 0.084 | 0.083982 | +0.000018 | **OK** | da12_q4km.json / pairs / 9b / placebo_max |
| `E27_9b_bpw` | 4.98 | 4.979994 | +0.000006 | **OK** | da12_q4km.json / pairs / 9b / bpw |
| `E27_7b` | 0.846 | 0.846381 | -0.000381 | **OK** | da12_q4km.json / pairs / 7b / mean / point |
| `E27_7b_lo` | 0.792 | 0.791849 | +0.000151 | **OK** | da12_q4km.json / pairs / 7b / mean / lo |
| `E27_7b_hi` | 0.903 | 0.903011 | -0.000011 | **OK** | da12_q4km.json / pairs / 7b / mean / hi |
| `E27_7b_first` | 1.281 | 1.280864 | +0.000136 | **OK** | da12_q4km.json / pairs / 7b / first / point |
| `E27_7b_second` | 0.412 | 0.411897 | +0.000103 | **OK** | da12_q4km.json / pairs / 7b / second / point |
| `E27_7b_pl` | 0.309 | 0.308814 | +0.000186 | **OK** | da12_q4km.json / pairs / 7b / placebo_max |
| `E27_7b_bpw` | 4.824 | 4.824039 | -0.000039 | **OK** | da12_q4km.json / pairs / 7b / bpw |
| `E27_v` | REPEATED | REPEATED | — | **OK** | da12_q4km.json / pairs / 7b / verdict |
| `E27_w23` | 0.836 | 0.836236 | -0.000236 | **OK** | da12_q4km.json / pairs / 7b / windows_23_31_description_no_verdict / mean / point |
| `E27_unt_uk` | -0.179 | -0.178553 | -0.000447 | **OK** | da12_q4km.json / pairs / 7b / untaught_signed / ukr |
| `E27_unt_tr` | 0.439 | 0.439076 | -0.000076 | **OK** | da12_q4km.json / pairs / 7b / untaught_signed / tur |

## 3. Контекст: усі 15 інтервалів `core_intervals.json`

| # | Назва | point | lo | hi | file / path | where |
|---|---|---|---|---|---|---|
| 1 | Llama-2 NTREX, Polish | +0.143428 | -0.004902 | +0.298531 | `results/2026-12-22_support/da13_cache.json` / ntrex \| llama2 / per_token / pol | main_8 |
| 2 | Mistral siblings NTREX, no English | +1.071711 | +0.985846 | +1.164237 | `results/2026-12-22_support/d2_beside.json` / ntrex \| siblings 7b / sum | main_8 |
| 3 | Llama-2 NTREX, own language against the base | +0.056659 | -0.015012 | +0.114734 | `results/2026-12-22_support/da13_cache.json` / ntrex \| llama2 / against_base / own_language_cheaper | main_8 |
| 4 | Llama-2 WMT24++, own language against the base | +0.091120 | +0.043876 | +0.140866 | `results/2026-12-22_support/da13_cache.json` / wmt24pp \| llama2 / against_base / own_language_cheaper | main_8 |
| 5 | base-adapted pairs, NTREX, 11 | +0.525978 | +0.340368 | +0.736921 | `results/2026-12-22_support/d2_eleven.json` / eleven_pairs / did | main_8 main |
| 6 | base-adapted pairs, WMT24++, 8 | +0.516165 | +0.283626 | +0.789880 | `results/2026-12-22_support/d2_beside.json` / wmt24pp \| all / did | main_8 main |
| 7 | English is the translation, same text | +0.596764 | +0.448586 | +0.726516 | `results/2026-12-22_support/direction.json` / same_text / surcharge_when_english_is_the_translation | main_8 main |
| 8 | English is the translation, per token | +0.324254 | +0.240822 | +0.414786 | `results/2026-12-22_support/direction.json` / per_token / surcharge_when_english_is_the_translation | main_8 main |
| 9 | original matters, WMT18 | +0.079957 | +0.008653 | +0.143860 | `results/2026-12-22_support/direction.json` / same_text / direction_effect_wmt18 | main_8 main |
| 10 | Ukrainian per token, rule B1 | +0.116110 | -0.041741 | +0.292352 | `results/2026-12-22_bits/verdicts.json` / B1 / ntrex / a | main_8 main |
| 11 | order, our grid | +0.862506 | +0.654475 | +0.971537 | `results/2026-12-22_support/weights.json` / order | main_8 main |
| 12 | order, Q4_K_M | +0.791700 | +0.550447 | +0.934070 | `results/2026-12-22_support/gguf.json` / order | main_8 main |
| 13 | order without DE and UK, our grid | +0.620867 | +0.071827 | +0.955529 | `results/2026-12-22_support/nbsp_check.json` / without two others: deu, ukr / quantized weights against cache | main |
| 14 | order without DE and UK, Q4_K_M | +0.565689 | +0.011532 | +0.929081 | `results/2026-12-22_support/nbsp_check.json` / without two others: deu, ukr / Q4_K_M against cache | main_8 main |
| 15 | weights Mistral, Ukrainian | +0.579506 | +0.426064 | +0.728951 | `results/2026-12-22_support/weights_control_7b.json` / dearer in Bielik ukr | main_8 main |

Примітка: `expected_numbers.json` v6 містить лише частину цих інтервалів (D-A13/D-A14/D2-11 додаються окремо в `expected_numbers_v7_additions.json`); тому тут порівнювалися лише наявні в ньому CI-межі. Поза `_lo`/`_hi` помічено (не виправлялося): `B1` point у `expected_numbers.json` = 0.136, тоді як `core_intervals` B1 point = 0.116109 (імовірно, інший/старіший склад моделей; варто звірити збирачу окремо).
