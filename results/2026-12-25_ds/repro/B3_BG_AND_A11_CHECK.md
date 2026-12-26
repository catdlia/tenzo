# Перевірка `main_8.tex`: `B3_BG`, `B2/B3` і `A11` проти `bits@8b8fc5e7`

Дата: 26.12.2026. Гілка `agent2/2026-12-25-ds`. Read-only: `paper@6116f648:paper/latex/main_8.tex`,
`bits@8b8fc5e7:results/2026-12-22_bits/verdicts.json` і `pool.csv`, `bits@8b8fc5e7` дані `support/data` +
`bits/data` (формула A11 відтворена з `release/pkg_src/scripts/section_ab.py`). `release/`/`paper/` не змінювалися.

## 1. B3_BG: чи є в `main_8.tex` твердження «confirmed»?

**Ні, застарілого твердження про `B3_BG` як `confirmed` у `main_8.tex` немає.**
Пошук у `main_8.tex` @ `6116f648`:

- рядок 197 (єдине місце про B1/B2/B3): «Ukrainian per token: … *undetermined*, $+0.12$ $[-0.04, 0.29]$;
  **Polish, Czech, Turkish confirmed**, of them only Turkish also by the $t$ interval % B1 B2»
  — це рівно `B2_PL`, `B2_CS`, `B2_TR`, **без** болгарської/B3;
- рядок 129/136: «a third language on Mistral-7B, Bulgarian … *consistent*» і «the Bulgarian model on
  Mistral-7B is consistent here too ($1.16$, $0.80$)» — це `E25` (BgGPT-7B), не `B3_BG` (правило B1);
- рядок 254: «not Bulgarian or Greek % A12» — це обмеження D-A11, не B3;
- слова `B3_BG`, `confirmed` про болгарську B1 або «Bulgarian confirmed» у `main_8.tex` відсутні.

Отже, текст уже мовчить про `B3_BG`/`B3_DE`/`B3_EL`; після 13-модельного `pool.csv@8b8fc5e7`
`B3_BG_v` справді став `inconclusive` (а `B3_BG` point `0.1269`), але в статті немає суперечного
твердження `confirmed`, яке треба прибирати. Застарілим є лише `expected_numbers.json` (`B3_BG_v=confirmed`,
`B3_BG=.144`), не `main_8.tex` (див. `V6_TO_V7_DRIFT_SCAN.md`).

## 2. B1/B2/B3 проти `bits@8b8fc5e7`

`pool.csv@8b8fc5e7`, `corpus=ntrex, variant=a, target_L=16` (13 моделей, family-зважене середнє):

| Група | Мова | 13 моделей @8b8fc5e7 | 95% CI | t-інтервал | share>0 | вердикт | `main_8.tex` @6116f648 | Збіг? |
|---|---|---|---|---|---|---|---|---|
| B1 | ukr | 0.1161 | [−0.0417, 0.2924] | [−0.0958, 0.3281] | 0.615 | невизначено | рядок 197: *undetermined*, $+0.12$ $[-0.04, 0.29]$ | **так** |
| B2 | pol | 0.1881 | [0.0322, 0.3613] | [−0.0176, 0.3937] | 0.769 | підтверджено | рядок 197: «Polish, Czech, Turkish confirmed» | **так** |
| B2 | ces | 0.2477 | [0.0619, 0.4533] | [−0.0075, 0.5028] | 0.769 | підтверджено | те саме | **так** |
| B2 | tur | 0.2632 | [0.0783, 0.4521] | [0.0137, 0.5127] | 0.769 | підтверджено | те саме + «only Turkish also by the $t$ interval» | **так** |
| B3 | bul | 0.1269 | [−0.0244, 0.2880] | [−0.0647, 0.3184] | 0.692 | невизначено | не згадано | **так** (немає хибного confirmed) |
| B3 | deu | 0.0636 | [−0.0444, 0.1910] | [−0.0737, 0.2010] | 0.615 | невизначено | не згадано | **так** |
| B3 | ell | −0.0544 | [−0.2305, 0.1475] | [−0.2975, 0.1887] | 0.462 | невизначено | не згадано | **так** |

Тобто текст `main_8.tex` у рядках B1/B2/B3 **узгоджується з 13-модельним `8b8fc5e7`**:
B1 невизначено; B2 усі три підтверджені, і лише турецька має t-інтервал > 0; B3 усі три невизначені
й не згадані. Старі числа `expected_numbers.json` (B2_PL .203, B2_CS .260, B2_TR .276,
B3_BG .144, B3_BG_v confirmed, B3_DE .075, B3_EL −.019) — дрейф v6, не текст статті
(див. `V6_TO_V7_DRIFT_SCAN.md`, §2).

## 3. A11 у `main_8.tex`: п'ять моделей і числа відстають від `8b8fc5e7`

`main_8.tex:256`:
> «Polish and Czech NTREX windows contain no-break spaces, WMT24++ has none in these languages; same text,
> **five models with both corpora**: Polish $+0.78$ and $+0.59$, Czech $+0.71$ and $+0.64$; …»

Відтворення A11 за формулою `section_ab.py` (family mean, bootstrap `w_a11`/`fw_a11` з `default_rng(0)`,
4000 вибірок; `ms_a11` = моделі Pool A, у яких є всі 7 мов у `ntrex` і `wmt24pp`):

| Набір моделей | `ms_a11` | families | PL NTREX | PL WMT24++ | PL diff | CS NTREX | CS WMT24++ | CS diff |
|---|---|---|---|---|---|---|---|---|
| `1370bd02` (як у paper) | **5** | 4 | 0.782580 | 0.592857 | 0.189723 | 0.712331 | 0.636136 | 0.076196 |
| у `main_8.tex` (округл.) | 5 | 4 | 0.78 | 0.59 | 0.19 | 0.71 | 0.64 | 0.08 |
| **`8b8fc5e7` (усі придатні)** | **7** | 6 | **0.814298** | **0.673094** | **0.141204** | **0.748612** | **0.689691** | **0.058921** |
| `8b8fc5e7` з legacy-фільтром 5 моделей | 5 | 4 | 0.782580 | 0.592857 | 0.189723 | 0.712331 | 0.636136 | 0.076196 |

Причина різниці: у `744cfe79` (між `1370bd02` і `8b8fc5e7`) `falcon3-3b` і `phi-4-mini` отримали
WMT24++ (усі 8 мов). У `8b8fc5e7` до старих 5 моделей (`gemma-2-2b-it`, `gemma-2-9b-it`, `gemma-3-4b-it`,
`mistral-7b-v0.1`, `tinyllama-1.1b-intermediate-step-1431k-3t`) додаються `falcon3-3b-base` і
`phi-4-mini-instruct` → `ms_a11` = **7** (6 families). Тому числа в `main_8.tex:256` (0.78/0.59/0.71/0.64)
і `expected_numbers.json` (`A11_n=5`, `A11_pn/pw/cn/cw`) **відповідають старому 5-модельному набору** й
**не відповідають** перерахунку на даних `8b8fc5e7` без фільтра.

Що з цим робити (рішення paper/agy, не редагував):
- або оновити `main_8.tex:256` (і `main.tex`, `numbers_short.md`, `expected_numbers.json`: `A11_n=7`,
  PL `+0.81/+0.67`, CS `+0.75/+0.69`, diff `0.14/0.06`, 6 families) на новий 7-модельний набір;
- або явно зафіксувати legacy-набір 5 моделей у `section_ab.py`/специфікації (як `A11_LEGACY_MODELS` у
  `test_v7_filters.py`), щоб `reproduce.py` давав числа статті.

Інші числа в `main_8.tex:256` (`0.82` weights, `0.76` Q4KM, `0.85` grid, `0.78/0.82` на шести вікнах) —
це `G13`/`nbsp`-перевірки, не A11; їх не змінюємо.

## Підсумок

| Перевірка | Результат |
|---|---|
| `B3_BG` як `confirmed` у `main_8.tex` | **не згадано** (рядок 129/136 — це E25 BgGPT, не B3); хибного confirmed немає |
| `B2_PL/CS/TR` у `main_8.tex` vs `8b8fc5e7` | **збіг**: усі три confirmed; t-інтервал > 0 лише в Turkish |
| `B3_DE/B3_EL` у `main_8.tex` vs `8b8fc5e7` | **збіг**: не згадані; обидва inconclusive |
| `B1` у `main_8.tex` vs `8b8fc5e7` | **збіг**: `+0.12 [-0.04,0.29]`, undetermined |
| `A11` у `main_8.tex` vs `8b8fc5e7` | **ВІДСТАЄ**: у тексті 5 моделей і 0.78/0.59/0.71/0.64 (старий набір); на `8b8fc5e7` придатних **7** (додано falcon3-3b, phi-4-mini) → 0.814/0.673/0.749/0.690, diff 0.141/0.059; потрібне рішення: оновити або legacy-фільтр 5 |
