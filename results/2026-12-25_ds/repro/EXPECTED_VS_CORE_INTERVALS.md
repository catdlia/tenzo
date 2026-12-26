# `release/expected_numbers.json`: CI-межі проти `core_intervals.json` і закритих bits JSON

Дата: 2026-12-26. Гілка: `agent2/2026-12-25-ds`. Скрипт: `results/2026-12-25_ds/repro/audit_expected_vs_core_intervals.py` (read-only `git show`).

- `release/expected_numbers.json`: `origin/agent2/2026-12-24-agy` @ `5a134e4acd514a4d6f3a567a3b69589d646aaa84` (оновлено `G2_lo` 0.539→0.550 у `5a134e4a`).
- `results/paper/core_intervals.json`: `origin/claude/2026-12-22-paper` @ `6116f648778286157e10f9ff15a90b239149aa86` (core commit `8b8fc5e7`).
- закриті bits JSON: `origin/claude/2026-12-22-bits` @ `8b8fc5e7f5b5b575eb1af7d5581a5ad16befa03f` (`results/2026-12-22_support/*.json`; дані D-A9/16–21 не відкривалися).

## Підсумок

- Перевірено CI-меж (`_lo`/`_hi`) у `expected_numbers.json`: **23** (мапляться на core_intervals/закриті bits JSON: 14; без відповідника там: 9).
- З них **OK (у межах 3-знакового округлення): 12**; проблемних: **2**: `V1_lo` ВІДСТАЄ (поза tol), `E7_nt_lo` РОЗБІЖНІСТЬ ОКРУГЛЕННЯ.
- `G2_lo` уже виправлено (0.550; було 0.539) — збігається з `order, Q4_K_M / lo` = 0.550447.
- Інші знайдені відставання: див. таблицю нижче (V1_lo — старе зерно paper; E7_nt_lo — дрібне округлення).
- `core_intervals.json` і закриті bits JSON узгоджені між собою в усіх 14 маплених межах.

## 1. Усі CI-межі, що мапляться на `core_intervals.json` / закриті bits JSON

Статус: `OK` = |expected − authoritative| ≤ 0.0005 (правильне 3-знакове округлення); `РОЗБІЖНІСТЬ ОКРУГЛЕННЯ` = в межах `tol`, але не те 3-знакове округлення; `ВІДСТАЄ (поза tol)` = виходить за `tol`.

| ID | Що це | expected (tol) | authoritative | звідки | diff | до 3 знаків | Статус |
|---|---|---|---|---|---|---|---|
| `A12_st_l` | D-A11 reverse EN same text (lo) | 0.449 (±0.008) | 0.448586301 | `direction.json` / same_text / surcharge_when_english_is_the_translation / lo / core `English is the translation, same text/lo` | +0.000414 | 0.449 | **OK** |
| `A12_st_h` | D-A11 reverse EN same text (hi) | 0.727 (±0.008) | 0.726516193 | `direction.json` / same_text / surcharge_when_english_is_the_translation / hi / core `English is the translation, same text/hi` | +0.000484 | 0.727 | **OK** |
| `A12_pt_l` | D-A11 reverse EN per token (lo) | 0.241 (±0.008) | 0.240821818 | `direction.json` / per_token / surcharge_when_english_is_the_translation / lo / core `English is the translation, per token/lo` | +0.000178 | 0.241 | **OK** |
| `A12_pt_h` | D-A11 reverse EN per token (hi) | 0.415 (±0.008) | 0.414785670 | `direction.json` / per_token / surcharge_when_english_is_the_translation / hi / core `English is the translation, per token/hi` | +0.000214 | 0.415 | **OK** |
| `V1_lo` | Sim weights vs cache r (lo) | 0.644 (±0.006) | 0.654475401 | `weights.json` / order / lo / core `order, our grid/lo` | -0.010475 | 0.654 | **ВІДСТАЄ (поза tol)** |
| `V1_hi` | Sim weights vs cache r (hi) | 0.972 (±0.006) | 0.971536929 | `weights.json` / order / hi / core `order, our grid/hi` | +0.000463 | 0.972 | **OK** |
| `G2_lo` | D-A7 Q4_K_M r (lo) | 0.55 (±0.008) | 0.550447390 | `gguf.json` / order / lo / core `order, Q4_K_M/lo` | -0.000447 | 0.550 | **OK** |
| `G2_hi` | D-A7 Q4_K_M r (hi) | 0.934 (±0.008) | 0.934070471 | `gguf.json` / order / hi / core `order, Q4_K_M/hi` | -0.000070 | 0.934 | **OK** |
| `E7_nt_lo` | D2 NTREX 9 pairs DiD (lo) | 0.324 (±0.008) | 0.323249667 | `d2_beside.json` / ntrex \| all / did / lo | +0.000750 | 0.323 | **РОЗБІЖНІСТЬ ОКРУГЛЕННЯ** |
| `E7_nt_hi` | D2 NTREX 9 pairs DiD (hi) | 0.806 (±0.008) | 0.805500710 | `d2_beside.json` / ntrex \| all / did / hi | +0.000499 | 0.806 | **OK** |
| `E16_lo` | Siblings 7B weights NTREX (lo) | 0.787 (±0.006) | 0.786824956 | `weights_siblings_7b.json` / mean / lo | +0.000175 | 0.787 | **OK** |
| `E16_hi` | Siblings 7B weights NTREX (hi) | 0.901 (±0.006) | 0.900697198 | `weights_siblings_7b.json` / mean / hi | +0.000303 | 0.901 | **OK** |
| `E17_dlo` | 7B weights effect-minus-largest (lo) | 0.305 (±0.006) | 0.305387589 | `weights_control_7b.json` / effect - largest contrast / lo | -0.000388 | 0.305 | **OK** |
| `E17_dhi` | 7B weights effect-minus-largest (hi) | 0.422 (±0.006) | 0.422140826 | `weights_control_7b.json` / effect - largest contrast / hi | -0.000141 | 0.422 | **OK** |

### Що саме ще відстає (крім виправленого `G2_lo`)

- **`V1_lo`** (Sim weights vs cache r (lo)): у `expected_numbers.json` = **0.644** (tol 0.006); authoritative = **0.654475401** (`weights.json` / order / lo); різниця **-0.010475**, правильне 3-знакове округлення **0.654**; статус **ВІДСТАЄ (поза tol)**.
  - Це стара нижня межа з paper seed (`numbers_short.md`: 0.644); у `paper@6116f648` інтервал уже 0.65 з `core_intervals.json` (`weights.json order.lo` = 0.654475). Оновити `expected` на 0.654 (tol 0.006).
- **`E7_nt_lo`** (D2 NTREX 9 pairs DiD (lo)): у `expected_numbers.json` = **0.324** (tol 0.008); authoritative = **0.323249667** (`d2_beside.json` / ntrex | all / did / lo); різниця **+0.000750**, правильне 3-знакове округлення **0.323**; статус **РОЗБІЖНІСТЬ ОКРУГЛЕННЯ**.
  - Це 9-парний NTREX `d2_beside.json ntrex | all did.lo` = 0.3232497; правильне 3-знакове округлення 0.323, у файлі 0.324 (різниця +0.00075; у межах tol 0.008, але не округлення). Оновити `expected` на 0.323.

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
