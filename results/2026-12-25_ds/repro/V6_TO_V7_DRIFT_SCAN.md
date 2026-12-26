# V6 → V7 drift scan: `release/expected_numbers.json` між `bits@1370bd02` і `bits@8b8fc5e7`

Дата: 26.12.2026. Гілка `agent2/2026-12-25-ds`. Read-only (`git show`), без редагування `release/`,
`paper/`, `master`. Об'єкт: `origin/agent2/2026-12-24-agy:release/expected_numbers.json` @ `916f86c6`
(271 запис; далі — v6 expected). Джерело змін: `origin/claude/2026-12-22-bits` між
`1370bd02` (pin у `release/sources.json` v6) і `8b8fc5e7` (core commit `paper@6116f648`).

## 1. Що змінилося в `bits` між `1370bd02` і `8b8fc5e7`

| Коміт | Що додано/змінено | Що з цього впливає на v6 `expected_numbers.json` |
|---|---|---|
| `744cfe79` | `qwen3-8b` додано в `results/2026-12-22_bits/data/` (`pool=true`, family Qwen3) → B1 pool 12→13 моделей; `pool.csv`, `verdicts.json` B1/B2/B5 перераховано; `support/data/falcon3-3b` і `phi-4-mini` доповнено 32 вікнами WMT24++ (8 мов) | **B1/B2/B3** (8 полів) — прямо; **A11\*** — через появу WMT24++ у falcon3-3b/phi-4-mini; **A\*/B4–B7** — лише якщо не додати v7 Pool A excludes (див. §5); `support/verdicts.json` D6/D5 змінилися, але D6/D5 немає серед ID v6 expected |
| `4c567f3a`, `5159d63d` | `direction.json` (D-A11, 6 моделей; reverse EN) | **A12\*** уже в v6 expected і вже збігається з `direction.json` @ `5159d63d` (той самий файл у `8b8fc5e7`); drift 0 |
| `8060052e` | `da14_control.json`, `support/data/occiglot-7b.legacy32` (D-A14) | нові числа → `E24_*` у v7 additions; старі v6 ID не залежать, крім ризику Pool A без excludes |
| `27755b7f` | `da13_cache.json`, `da13_weights.json`, нові `support/data/{llama-2-7b,qra-7b,leolm-llama2-7b,bggpt-7b}.legacy32` (D-A13) | нові числа → `E22_*`, `E23_*`, `E25_*` у v7 additions; старі v6 ID — лише ризик Pool A без excludes |
| `84b3706c` | `d2_eleven.json` (D2 11 пар NTREX), `pairs.csv` уже мав 11 рядків | **E7\*** (див. §3): 5 полів замінюються в v7 additions; ще кілька залежать від фільтрів `_d2` |
| `6b384dbf` | `da12_q4km.json`, `support/gguf_da12/*` (D-A12) | нові числа → `E27_*` у v7 additions; старі `G*` (D-A7 `gguf.json`/`weights.json`/`nbsp_check.json`) не змінено |
| інші | лише плани/звіти/`D-A9` smoke | numbers не змінюють |

Перевірені closed-файли old vs new: `gguf.json`, `weights.json`, `weights_siblings*.json`;
`nbsp_check.json`, `cache_siblings.json`, `d2_beside.json`, `weights_control_7b.json`, `weights_base_7b.json` —
**не змінилися**. Тому v6 `V*`, `G*` і `E*` поза `E7/E8` не дрейфують; `F*`, `H*` не стосуються `bits`.

## 2. Прямий drift у v6 `B*` через `qwen3-8b` у пулі B1 (`pool.csv` old/new, той самий код)

`B1/B2/B3` в `expected_numbers.json` взяті з `results/2026-12-22_bits/pool.csv` (12 моделей, `1370bd02`).
Новий `pool.csv` @ `8b8fc5e7` — 13 моделей (додано `qwen3-8b`); порівняння:

| ID expected | v6 expected | було (`1370bd02`, 12 моделей) | стало (`8b8fc5e7`, 13 моделей) | зміна | дія |
|---|---|---|---|---|---|
| `B1` | 0.136 | 0.1358 (0.135841) | **0.1161 (0.116110)** | −0.019732 | оновити 0.136→0.116; label 12→13 models |
| `B1_v` | inconclusive | невизначено | невизначено | без змін | лишити |
| `B2_PL` | 0.203 | 0.2033 | **0.1881** | −0.0152 | оновити 0.203→0.188 |
| `B2_CS` | 0.260 | 0.2599 | **0.2477** | −0.0122 | оновити 0.260→0.248 |
| `B2_TR` | 0.276 | 0.2757 | **0.2632** | −0.0125 | оновити 0.276→0.263 |
| `B3_BG` | 0.144 | 0.1435 | **0.1269** | −0.0166 | оновити 0.144→0.127 |
| `B3_BG_v` | confirmed | підтверджено (lo=+0.0025, share=0.750) | **невизначено** (lo=−0.0244, share=0.692) | вердикт змінився | оновити confirmed→inconclusive |
| `B3_DE` | 0.075 | 0.0748 | **0.0636** | −0.0112 | оновити 0.075→0.064 |
| `B3_EL` | -0.019 | −0.0192 | **−0.0544** | −0.0352 | оновити −0.019→−0.054 |

Отже, крім уже відомого `B1`, дрейфують ще **7 полів** `B2_*`/`B3_*` (усього 8 полів);
`B1_v` не змінюється, `B2_*` вердикти лишаються підтвердженими, `B3_DE`/`B3_EL` лишаються
невизначеними. `B8_Q14/G12/G27/G27n` від `big` не змінилися (qwen3-8b не доданий у `B8` v6;
нове значення `Qwen3-8B` з'являється в paper/numbers_short, але його немає ні у v6 expected,
ні у v7 additions — окремий новий ID, не drift старого).

Деталі `B1` — у `B1_DIFF_NOTE.md`.

## 3. Drift у v6 `E7*` через D2-11 (`d2_beside` 9 пар → `d2_eleven` 11 пар)

Старі v6 `E7_nt*` — 9-парний знімок (`d2_beside.json`), нові — 11 пар (`d2_eleven.json`) після додавання
двох пар Llama-2:

| ID expected | v6 expected | було 9 пар / legacy | стало 11 пар (`d2_eleven`) | статус у v7 |
|---|---|---|---|---|
| `E7_nt` | 0.554 | 0.553987 | **0.525978** → 0.526 | замінюється в additions (94 OK) |
| `E7_nt_lo` | 0.323 (оновлено `916f86c6`) | 0.323250 | **0.340368** → 0.340 | замінюється |
| `E7_nt_hi` | 0.806 | 0.805501 | **0.736921** → 0.737 | замінюється |
| `E7_nt_dr` | 0.324 | 0.323993 | **0.311239** → 0.311 | замінюється |
| `E7_nt_n` | 9 | 9 | **11** | замінюється |
| `E7_ng` | 0.79 (4 пари) | 0.792313 (4 пари) | **0.661521** (6 non-Gemma пар) | НЕ в additions; `open_items`: перерахувати або legacy-фільтр |
| `E7_ng_n` | 4 | 4 | **6** | НЕ в additions; те саме |
| `E7_l_nt` | 0.409 (7 пар legacy) | 0.409 | **0.407184** (9 пар, без Mistral) | НЕ в additions; різниця 0.00182 (у межах tol 0.003), але число/пари змінилися; `open_items` |
| `E7_wm`, `E7_wm_n`, `E7_l_wm` | 0.52 / 8 / 0.339 | 8 пар / 6 legacy | за задумом **8 / 8 / 6** (paper/additions кажуть WMT лишається 8 пар, бо Llama-2 має лише 3 мови WMT) | **ризик коду**: `section_e._d2` не перевіряє «усі 7 мов»; `llama-2-7b/qra-7b/leolm-llama2-7b` мають WMT `deu/eng/pol`, тому `others` непорожнє (deu/pol) і код v6 додасть 2 пари до WMT (10 пар) → `E7_wm/E7_wm_n/E7_l_wm` зміняться, якщо не додати явний фільтр «усі 7 мов» або legacy-список |
| `E8_nt_v/dr`, `E8_wm_v/dr`, `E8_l_nt/l_wm` | як у v6 | 9/8/7/6 | 9/8/7/6 | нові Llama-2 не мають `tokens_summary.csv`/p2, тому `_d2(..., p2_noise)` їх пропускає; drift 0 (як у `open_items`) |

`E7_nt`/`E7_wm` у v6 не один ID; всього 5 замін у additions і 3+3 ризики поза ними (див. §6).

## 4. D-A11, D-A13, D-A14, D-A12: старі v6 ID не дрейфують

- **D-A11 (`A12_*`)**: `direction.json` @ `5159d63d` (pin `bits_da11` у `release/sources.json`) і
  @ `8b8fc5e7` ідентичні; v6 `A12_st/st_l/st_h/st_n/st_o/st_d`, `A12_pt/pt_l/pt_h/pt_n/pt_o/pt_d`,
  `A12_st_v`/`A12_pt_v` збігаються в межах округлення (макс. |diff| 0.00048; `A12_pt_d` expected 0.0
  проти `direction.json` −0.00154 у межах tol 0.004). `A12_t_r`/`A12_t_n` (0.48/0.60) — окремі
  paper/token-share значення, не з `direction.json`, у 8b8fc5e7 не змінилися.
- **D-A13/D-A14/D-A12**: усі нові числа — в `expected_numbers_v7_additions.json` (E22/E23/E24/E25/E27);
  повторна перевірка: **94/94 OK** проти closed JSON @8b8fc5e7 і core_intervals (див.
  `EXPECTED_VS_CORE_INTERVALS.md`, §2b). Старі v6 `E*`/`G*` цих моделей не містять.
- **V***: `weights/pool_sim` (colab) і `weights.json` не змінилися → V1..V5 не дрейфують
  (`V1_lo 0.654` — це синхронізація з core_intervals, не зміна між bits-рефами).
- **G***: `weights_gguf`, `weights_siblings_sim`, `weights_base_7b_sim`, `gguf.json`, `nbsp_check.json`
  не змінилися → G1..G12, G_E1..G_E3 не дрейфують; D-A12 у `gguf_da12` новий, старих G не зачіпає.
- **A9/A10/A9a/B8_G\*** (big-моделі `large_models`) не змінилися.

## 5. Pool A, `A*` і `A11` — що буде без v7-фільтрів

`support/data` @ `8b8fc5e7` додає нові моделі (`llama-2-7b`, `occiglot-7b`, `qra-7b`, `leolm-llama2-7b`,
`bggpt-7b`) і WMT24++-вікна для `falcon3-3b`, `phi-4-mini`. У `cache/b1` @ `8b8fc5e7` з'являється
`qwen3-8b-base` (`pool=true`).

- **Якщо підняти pin `bits` до `8b8fc5e7` БЕЗ v7 Pool A excludes**: `pool_a_cells` бере нові
  неадаптовані `llama-2-7b-hf`, `occiglot-7b-de-en`, `qwen3-8b-base` → Pool A 19→22; дрейфують
  `A1*`, `A2*`, `A3*`, `A3a*`, `A3b`, `A3c`, `A4`, `A5*`, `A6*`, `A7*`, `A8*`, `B4`, `B5*`,
  `B6*`, `B7` (усі залежать від `pool_a_cells`). **Обов'язково** додати v7 explicit excludes
  (див. `RELEASE_V7_NOTES_FOR_PACKAGER.md`, §4) перед bump.
- **З v7 excludes (Pool A=19)** `A1–A8`, `B4–B7` лишаються як у v6 (Ntrex-дані старих 19 моделей не
  змінилися).
- **`A11*` — окремий випадок**: `falcon3-3b` і `phi-4-mini` у `8b8fc5e7` отримали повний WMT24++
  (8 мов), тому в `section_ab.py` фільтр `ms_a11` (потрібні всі 7 мов в обох корпусах) включає їх
  додатково до старих 5 моделей (у paper/numbers_short A11 ще «5 моделей з 19»); `A11_n`, `A11_pn`,
  `A11_pw`, `A11_pd`, `A11_cn`, `A11_cw`, `A11_cd` **зміняться** при перерахунку з новим pin.
  Потрібно або оновити expected/paper на новий набір (5→7 моделей), або явно зафіксувати старий
  список 5 моделей (як у paper) у коді/специфікації.
- `A9a` використовує жорсткий `POOL_A_DIRS` (19) + big; нові моделі не входять; `A9`, `A10`,
  `B8_G*` — `large_models`, не змінені.

## 6. Підсумок: що оновити/вирішити при підйомі `bits` на `8b8fc5e7`

| Група | Записи | Статус |
|---|---|---|
| `B*` (qwen3-8b) | `B1` 0.136→0.116, `B2_PL` .203→.188, `B2_CS` .260→.248, `B2_TR` .276→.263, `B3_BG` .144→.127, `B3_BG_v` confirmed→inconclusive, `B3_DE` .075→.064, `B3_EL` −.019→−.054 | **оновити в `expected_numbers.json`** (8 полів; `B1_v` без змін) |
| `E7` (D2-11) | `E7_nt`, `E7_nt_lo`, `E7_nt_hi`, `E7_nt_dr`, `E7_nt_n` → 11-парні значення | **замінити** з `expected_numbers_v7_additions.json` (94/94 OK) |
| `E7` open-items | `E7_ng` .79→.662 (0.6615), `E7_ng_n` 4→6, `E7_l_nt` .409→.407 (9 пар) | перерахувати й оновити **або** явно legacy-фільтр; у additions їх немає |
| `E7` WMT/legacy ризик | `E7_wm`, `E7_wm_n`, `E7_l_wm` | мають лишитися 8/8/6 пар; додати фільтр «усі 7 мов» у `_d2` (інакше 10 пар з Llama-2 WMT) |
| `E8*` | 6 полів | без змін (p2 немає для Llama-2 → пропускаються) |
| `A11*` | `A11_n/pn/pw/pd/cn/cw/cd` | вирішити: оновити на новий набір (falcon3/phi тепер мають WMT) або зафіксувати legacy 5 моделей |
| Pool A `A1–A8`/`B4–B7` | — | без змін **лише** з v7 explicit excludes; без них 19→22 і всі залежні ID дрейфують |
| `A9/A10/A9a/B8*`, `V*`, `G*`, `A12*`, решта `E*` | — | drift 0 |

Нові значення D-A13/D-A14/D-A12 (`E22`, `E23`, `E24`, `E25`, `E27`) — не drift старих ID, а
додатки; усі 94 записи перевірено: **94/94 OK** (`EXPECTED_VS_CORE_INTERVALS.md`, §2b).
