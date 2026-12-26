# Звірка чисел `paper/latex/main_8.tex` із закритими джерелами

Скрипт: `results/2026-12-25_ds/repro/audit_main_tex_numbers.py` (лише `git show`, paper/ не змінюється).

- paper: `origin/claude/2026-12-22-paper` @ `c21cf8e338898a50eb813c1a438e0b0519f5dc5a`
- NUMBERS.md: `origin/agent2/2026-12-24-agy` @ `31eaf3d99eed2fc0af8d9959b7de71b44b0a64c9` (`results/2026-12-24_agy/numbers/NUMBERS.md`)
- закриті JSON: `origin/claude/2026-12-22-bits` @ `26e592648446ca19646181af758dbcced2e22f99`; відкрито лише whitelist із 16 файлів `results/2026-12-22_support/*.json`; дані D-A9/16/17/18/19/20/21 не відкривалися.
- джерела звірки: лише `main_8.tex`, `generated/tab_siblings.tex`, `generated/tab_text_cost.tex`, NUMBERS.md і закриті JSON.
- Примітка: попередній прохід бачив paper `47dedfca`; у `c21cf8e3` paper уже виправив 1.18 (BgGPT),
  абстракт (кеш 3/4, ваги 4/4), формулювання про впевненість (a fifth to two fifths),
  † (обидва корпуси 4B) і знак Occiglot/LeoLM; решта нижче — за поточним `c21cf8e3`.

**Підсумок прямих перевірок за закритими JSON:** OK: 37, ІНШИЙ БУТСТРЕП SEED (numbers_short.md): 6 (усього 43).

## 1. Прямі перевірки чисел `main_8.tex` за закритими JSON

| # | Де | Твердження | У main_8.tex | У даних | Статус | Джерело / примітка |
|---|---|---|---|---|---|---|
| 1 | main_8.tex:124 | first pair cache 0.25 and 0.24 on both corpora | 0.25, 0.24 | 0.2454, 0.2402 | **OK** | cache_siblings.json 4b ntrex/wmt24pp mean |
| 2 | main_8.tex:124 | Gemma-2-9B 0.50 and Mistral-7B 1.01 | 0.50, 1.01 | 0.4960, 1.0078 | **OK** | cache_siblings.json 9b/7b ntrex mean |
| 3 | tab_siblings.tex | tab_siblings MamayLM (UK) & cache, WMT24++ mean | 0.24 | 0.2402 | **OK** | cache_siblings.json 4b wmt24pp |
| 4 | tab_siblings.tex | tab_siblings MamayLM (UK) & cache, WMT24++ mean | 0.49 | 0.4896 | **OK** | cache_siblings.json 9b wmt24pp |
| 5 | tab_siblings.tex | tab_siblings Bielik (PL) & cache, WMT24++ mean | 0.92 | 0.9198 | **OK** | cache_siblings.json 7b wmt24pp |
| 6 | main_8.tex:130 | 7B cache NTREX 1.36 / 0.66 anchored | 1.36, 0.66 | 1.3568, 0.6587 | **OK** | cache_siblings.json 7b ntrex pol/deu |
| 7 | main_8.tex:136 | weights means 0.21, 0.43, 0.84 | 0.21, 0.43, 0.84 | 0.2141, 0.4268, 0.8430 | **OK** | weights_siblings.json/9b/7b ntrex mean |
| 8 | main_8.tex:137 | 7B weights UK -0.58 [-0.73, -0.43], DE -0.50 [-0.61, -0.39] | -0.58, -0.73, -0.43, -0.50, -0.61, -0.39 | -0.5795, -0.7290, -0.4261, -0.4994, -0.6092, -0.3907 | **OK** | weights_control_7b.json dearer in Bielik |
| 9 | main_8.tex:138 | control: 0.84 vs 0.48, diff 0.36 [0.31, 0.42], SD 0.51 | 0.84, 0.48, 0.36, 0.31, 0.42 | 0.8430, 0.4795, 0.3635, 0.3054, 0.4221 | **OK** | weights_control_7b.json effect/largest/SD |
| 10 | main_8.tex:139 | untaught spread SD 0.51 | 0.51 | 0.5119 | **OK** | weights_control_7b.json SD |
| 11 | main_8.tex:139 | DE beyond mean of 3: -0.50 [-0.58, -0.43] | -0.50, -0.58, -0.43 | -0.5029, -0.5761, -0.4323 | **OK** | weights_control_7b.json DE net all |
| 12 | main_8.tex:125 | Llama-2 NTREX mean 0.35 [0.30, 0.41] and PL +0.14 [-0.00, 0.29] | 0.35, 0.30, 0.41, +0.14, -0.00, 0.29 | 0.3521, 0.3019, 0.4076, 0.1434, -0.0049, 0.2985 | **ІНШИЙ БУТСТРЕП SEED (numbers_short.md)** | da13_cache.json ntrex llama2 — PL CI hi 0.29 у paper; JSON 0.2985/бутстреп paper 0.294 — інший бутстреп seed paper (numbers_short.md), не розбіжність; вердикти ті самі (agy/ds_agy_18); розбіжні: 0.29 vs 0.2985 |
| 13 | main_8.tex:125 | Llama-2 WMT24++ mean 0.32 [0.27, 0.36] | 0.32, 0.27, 0.36 | 0.3175, 0.2744, 0.3611 | **OK** | da13_cache.json wmt24pp llama2 |
| 14 | main_8.tex:136 | Llama-2 weights mean 0.30 [0.27, 0.33] | 0.30, 0.27, 0.33 | 0.3002, 0.2680, 0.3290 | **OK** | da13_weights.json ntrex llama2 |
| 15 | main_8.tex:126 | Llama-2 untaught CS/BG/UK -0.41 to -0.42 | -0.41, -0.42 | -0.4107, -0.4205 | **OK** | da13_cache.json ntrex llama2 untaught |
| 16 | main_8.tex:129 | BgGPT-7B 1.21/1.19 vs Bielik and 0.87/0.81 vs LeoLM | 1.21, 1.18, 0.87, 0.81 | 1.2065, 1.1847, 0.8741, 0.8098 | **OK** | da13_cache.json mistral third language same_text |
| 17 | main_8.tex:129 | BgGPT vocabulary Bulgarian 0.28 and 0.31 bits | 0.28, 0.31 | 0.2840, 0.3096 | **OK** | da13_cache.json tokens_bits bul |
| 18 | main_8.tex:136 | BgGPT weights 1.16 and 0.80 | 1.16, 0.80 | 1.1602, 0.8003 | **OK** | da13_weights.json same_text |
| 19 | main_8.tex:127 | Occiglot 0.88 [0.81, 0.95] and 0.76 [0.70, 0.82] | 0.88, 0.81, 0.95, 0.76, 0.70, 0.82 | 0.8751, 0.8058, 0.9524, 0.7604, 0.7024, 0.8198 | **OK** | da14_control.json ociglot mean |
| 20 | main_8.tex:127 | two German models differ by -0.13 and -0.16 | -0.13, -0.16 | -0.1327, -0.1594 | **OK** | da14_control.json two_german_models |
| 21 | main_8.tex:127 | 13% and 17% of the effect | 13, 17 | 13.1670, 17.3328 | **OK** | da14_control.json share_of_the_effect |
| 22 | main_8.tex:127 | without reference (Occiglot minus LeoLM): Polish -0.32/-0.40; German +0.02/+0.04 | -0.32, -0.40, +0.02, +0.04 | -0.3161, -0.3985, 0.0193, 0.0417 | **OK** | da14_control.json without_english two German (paper convention) — paper c21cf8e3 явно задав конвенцію: loss Occiglot - LeoLM; у JSON поле deu має протилежний знак (leolm-occiglot), тому в перевірці воно інвертоване: +0.0193/+0.0417 |
| 23 | main_8.tex:140 | Q4_K_M 4B 0.17 [0.15, 0.20], 9B 0.41 [0.37, 0.46], 7B 0.85 [0.79, 0.90] | 0.17, 0.15, 0.20, 0.41, 0.37, 0.46, 0.85, 0.79, 0.90 | 0.1745, 0.1480, 0.2021, 0.4135, 0.3668, 0.4584, 0.8464, 0.7918, 0.9030 | **OK** | da12_q4km.json means |
| 24 | main_8.tex:140 | Q4_K_M largest contrast 0.03, 0.08, 0.31 | 0.03, 0.08, 0.31 | 0.0282, 0.0840, 0.3088 | **OK** | da12_q4km.json placebo_max |
| 25 | main_8.tex:110 | Q4_K_M 4.8--5.1 bits per weight caption | 4.8, 5.1 | 4.8240, 5.1174 | **OK** | da12_q4km.json bpw |
| 26 | main_8.tex:172 | D2 11 pairs NTREX +0.53 [0.34, 0.74] | +0.53, 0.34, 0.74 | 0.5260, 0.3404, 0.7369 | **OK** | d2_eleven.json eleven_pairs did |
| 27 | main_8.tex:172 | D2 WMT24++ 8 pairs +0.52 [0.29, 0.80] | +0.52, 0.29, 0.80 | 0.5162, 0.2836, 0.7899 | **ІНШИЙ БУТСТРЕП SEED (numbers_short.md)** | d2_beside.json wmt24pp all did — JSON: 0.5162 [0.2836, 0.7899]; paper CI [0.291, 0.798] з власної вибірки — інший бутстреп seed paper (numbers_short.md), не розбіжність; вердикти ті самі (agy/ds_agy_18); розбіжні: 0.29 vs 0.2836; 0.80 vs 0.7899 |
| 28 | main_8.tex:173 | other three pairs +0.25, +0.57, +0.80 | +0.25, +0.57, +0.80 | 0.2467, 0.5719, 0.8015 | **OK** | d2_eleven.json other three non-sibling did |
| 29 | main_8.tex:194 | reverse direction +0.60 [0.45, 0.72], +0.32 [0.24, 0.41] | +0.60, 0.45, 0.72, +0.32, 0.24, 0.41 | 0.5968, 0.4486, 0.7265, 0.3243, 0.2408, 0.4148 | **ІНШИЙ БУТСТРЕП SEED (numbers_short.md)** | direction.json same_text — paper HI 0.722 з власної вибірки; вердикт той самий — інший бутстреп seed paper (numbers_short.md), не розбіжність; вердикти ті самі (agy/ds_agy_18); розбіжні: 0.72 vs 0.7265 |
| 30 | main_8.tex:194 | against +0.66 and +0.29 on NTREX | +0.66, +0.29 | 0.6585, 0.2909 | **OK** | direction.json ntrex same_text/per_token |
| 31 | main_8.tex:195 | original matters by 0.08 [0.01, 0.15] | 0.08, 0.01, 0.15 | 0.0800, 0.0087, 0.1439 | **ІНШИЙ БУТСТРЕП SEED (numbers_short.md)** | direction.json direction_effect_wmt18 — paper HI 0.1451 з власної вибірки; вердикт той самий — інший бутстреп seed paper (numbers_short.md), не розбіжність; вердикти ті самі (agy/ds_agy_18); розбіжні: 0.15 vs 0.1439 |
| 32 | main_8.tex:220 | grid r=0.86 [0.64, 0.97] | 0.86, 0.64, 0.97 | 0.8625, 0.6545, 0.9715 | **ІНШИЙ БУТСТРЕП SEED (numbers_short.md)** | weights.json order — paper LO 0.644 з власної вибірки; вердикт той самий — інший бутстреп seed paper (numbers_short.md), не розбіжність; вердикти ті самі (agy/ds_agy_18); розбіжні: 0.64 vs 0.6545 |
| 33 | main_8.tex:220 | Q4_K_M r 0.79 [0.54, 0.93] | 0.79, 0.54, 0.93 | 0.7917, 0.5504, 0.9341 | **ІНШИЙ БУТСТРЕП SEED (numbers_short.md)** | gguf.json order — paper LO 0.539 з власної вибірки; вердикт той самий — інший бутстреп seed paper (numbers_short.md), не розбіжність; вердикти ті самі (agy/ds_agy_18); розбіжні: 0.54 vs 0.5504 |
| 34 | main_8.tex:223 | Q8_0 0.43, Q6_K 0.49 | 0.43, 0.49 | 0.4282, 0.4914 | **OK** | gguf.json Q8_0/Q6_K order |
| 35 | main_8.tex:221 | TinyLlama 0.25 | 0.25 | 0.2486 | **OK** | gguf.json TinyLlama order |
| 36 | main_8.tex:256 | without PL/CS r 0.76 (Q4KM) and 0.85 (grid) | 0.76, 0.85 | 0.7629, 0.8465 | **OK** | nbsp_check.json all seven |
| 37 | tab_text_cost.tex | tab_text_cost r Falcon3-3B | 0.98 | 0.9819 | **OK** | gguf.json order.by_model |
| 38 | tab_text_cost.tex | tab_text_cost r Gemma-2-2B-IT | 0.88 | 0.8776 | **OK** | gguf.json order.by_model |
| 39 | tab_text_cost.tex | tab_text_cost r Granite-3.3-2B | 0.88 | 0.8768 | **OK** | gguf.json order.by_model |
| 40 | tab_text_cost.tex | tab_text_cost r Phi-4-mini | 0.82 | 0.8224 | **OK** | gguf.json order.by_model |
| 41 | tab_text_cost.tex | tab_text_cost r Salamandra-2B | 0.94 | 0.9429 | **OK** | gguf.json order.by_model |
| 42 | tab_text_cost.tex | tab_text_cost r TinyLlama-1.1B | 0.25 | 0.2486 | **OK** | gguf.json order.by_model |
| 43 | tab_siblings.tex / main_8.tex:124 | 4B WMT24++ dagger footnote matches text (both corpora) | dagger on both 4B cache rows; text: on both corpora (0.25, 0.24) | cache_siblings.json 4b ntrex 0.2454, wmt24pp 0.2402 | **OK** | tab_siblings.tex vs main_8.tex (paper c21cf8e3) — виправлено в paper c21cf8e3 (було лише 'first pair') |

## 2. Звірка з `NUMBERS.md` (24.12) і поточним `main_8.tex`

NUMBERS.md складено за `paper @ 9f2349fa`; поточна гілка `paper @ c21cf8e3` уже містить зміни 25–26.12. Нижче — чи кожен рядок NUMBERS.md ще знаходиться в тексті (усі його числа входять у текст).

Рядків у NUMBERS.md: 46; чисел paper-клітинки немає в поточному main_8.tex: 2.

| Де (24.12) | Твердження | Було в тексті | Статус 24.12 | Чому немає зараз |
|---|---|---|---|---|
| `main_8.tex:156` | Confidence-adjusted effects & % (4B, 9B, 7B) | 0.15, 0.38, 0.77; 19--40% | **УТОЧНИТИ** | із округлених значень Ґ15г (numbers_short.md): діапазон 18.4–38.9% ≈ «18–39%» або «19–40%» (зауваження BLIND8); варто вк |
| `main_8.tex:167 & WRITE_ME.md` | Pool A Qwen3-8B (26.12 closure) & «Що ще може змінитися» | 19 моделей у main_8.tex (примітка L167 про 26.12) | **ЗАСТАРІЛО** | WRITE_ME.md досі каже «друга німецька модель» і «D-A11 ще...» (перевірити); оновити текст після 26.12 |

Рядки NUMBERS.md, які позначені як проблеми/оновлення і станом на поточний main_8.tex:

- ``tab_siblings.tex:row2`` — 4B WMT24++ † footnote: status24=`**НЕ ЗБІГАЄТЬСЯ**`, paper-числа в поточному тексті: є. уточнити: чи 4B WMT24++ теж був після даних (перевірити), і узгодити текст із таблицею
- ``main_8.tex:156`` — Confidence-adjusted effects & % (4B, 9B, 7B): status24=`**УТОЧНИТИ**`, paper-числа в поточному тексті: немає. із округлених значень Ґ15г (numbers_short.md): діапазон 18.4–38.9% ≈ «18–39%» або «19–40%» (зауваження BLIND8); варто вказати «about 20–40%» чи точні три % поруч
- ``main_8.tex:224 & WRITE_ME.md`` — D-A14 Occiglot-7B (opened 24.12 22:07, 8060052e): status24=`**ЗАСТАРІЛО**`, paper-числа в поточному тексті: є. підтверджено 3 незалежними рахунками (core, agy, ds) — внести до main_8.tex і прибрати з TODO!
- ``main_8.tex:43,106,120-121,128,240 & WRITE_ME.md`` — D-A13 Llama-2 4th pair (opened 25.12 03:49, 27755b7f): status24=`**ТРЕБА ДОДАТИ**`, paper-числа в поточному тексті: є. підтверджено 3 рахунками (core, agy, ds): оновити «three pairs» → «four pairs (3 of 4 repeated, 4th undetermined on NTREX)»!
- ``main_8.tex:120-128,240 & tab_siblings.tex`` — D-A13 Mistral 3rd language BgGPT-7B (27755b7f): status24=`**ТРЕБА ДОДАТИ**`, paper-числа в поточному тексті: є. підтверджено 3 рахунками (core, agy, ds)
- ``main_8.tex:167 & WRITE_ME.md`` — Pool A Qwen3-8B (26.12 closure) & «Що ще може змінитися»: status24=`**ЗАСТАРІЛО**`, paper-числа в поточному тексті: немає. WRITE_ME.md досі каже «друга німецька модель» і «D-A11 ще...» (перевірити); оновити текст після 26.12

## 3. Числа, які не перевіряються прямо закритими JSON і відсутні в NUMBERS.md (нові / незакриті цим проходом)

Це десяткові/відсоткові числа в `main_8.tex`, які не входять у жодну з прямих перевірок і не зустрічаються в NUMBERS.md. Частина з них — параметри/пороги (напр. 4.8–5.3 біта, 0.5, 32 вікна), частина — числа з інших джерел (paper-перерахунки A1–A3/A9/Qwen3-8B, результати D-A12 з іншої формули, A12/A13, NLL, голка). Їх треба звіряти окремо; тут вони лише перелічені, щоб нічого не загубити.

Знайдено 10 згадок:

| Рядок | Число | Контекст |
|---|---|---|
| 125 | `-0.009` | \item Llama-2-7B, in the same paragraph: \emph{undetermined} on NTREX, where the mean is $0.35$ $[0.30, 0.41]$ but Polish alone $+0.14$ $[-0.00, 0.29] |
| 125 | `+0.003` | \item Llama-2-7B, in the same paragraph: \emph{undetermined} on NTREX, where the mean is $0.35$ $[0.30, 0.41]$ but Polish alone $+0.14$ $[-0.00, 0.29] |
| 130 | `1.56` | \item how the effect on Mistral-7B splits between the two languages depends on the reference, Polish / German: $1.36$ / $0.66$ against English, $1.02$ |
| 141 | `0.06` | \item next to it: sizes near those of our grid in Table~\ref{tab:siblings}, but by another measure; with one formula for both, \qkm{} against our 16 l |
| 159 | `+0.83` | \item the rise in the sibling is \emph{not} special to that language (cache, 7B, NTREX): German in the Polish-taught model $+0.83$, five untaught lang |
| 159 | `+1.11` | \item the rise in the sibling is \emph{not} special to that language (cache, 7B, NTREX): German in the Polish-taught model $+0.83$, five untaught lang |
| 161 | `+0.06` | \item Llama-2-7B, without the reference: the taught language did \emph{not} get cheaper than in the base, change of the loss $+0.06$ $[-0.02, 0.12]$ o |
| 193 | `+0.07` | \item the rest is relative to English and \emph{uneven}: near zero for Greek, below zero in 33 of 133 cells; against German $+0.07$ $[-0.01, 0.18]$ %  |
| 197 | `+0.12` | \item Ukrainian per token: rule written before the data, on its own closed list of 14 models named with the rule, 13 of them measured; two are Gemma-2 |
| 232 | `0.007` | \item loss on the real text (rise of NLL, cache, description): same direction in the three pairs measured so (not Llama-2-7B), clear at 3 bits, weak a |

## 4. Висновки для ручної перевірки

- **ІНШИЙ БУТСТРЕП SEED (не розбіжність)** (main_8.tex:125): Llama-2 NTREX mean 0.35 [0.30, 0.41] and PL +0.14 [-0.00, 0.29] — у тексті `0.35, 0.30, 0.41, +0.14, -0.00, 0.29`, у даних `0.3521, 0.3019, 0.4076, 0.1434, -0.0049, 0.2985`. Межі: 0.29 vs 0.2985. PL CI hi 0.29 у paper; JSON 0.2985/бутстреп paper 0.294 — інший бутстреп seed paper (numbers_short.md), не розбіжність; вердикти ті самі (agy/ds_agy_18).
- **ІНШИЙ БУТСТРЕП SEED (не розбіжність)** (main_8.tex:172): D2 WMT24++ 8 pairs +0.52 [0.29, 0.80] — у тексті `+0.52, 0.29, 0.80`, у даних `0.5162, 0.2836, 0.7899`. Межі: 0.29 vs 0.2836; 0.80 vs 0.7899. JSON: 0.5162 [0.2836, 0.7899]; paper CI [0.291, 0.798] з власної вибірки — інший бутстреп seed paper (numbers_short.md), не розбіжність; вердикти ті самі (agy/ds_agy_18).
- **ІНШИЙ БУТСТРЕП SEED (не розбіжність)** (main_8.tex:194): reverse direction +0.60 [0.45, 0.72], +0.32 [0.24, 0.41] — у тексті `+0.60, 0.45, 0.72, +0.32, 0.24, 0.41`, у даних `0.5968, 0.4486, 0.7265, 0.3243, 0.2408, 0.4148`. Межі: 0.72 vs 0.7265. paper HI 0.722 з власної вибірки; вердикт той самий — інший бутстреп seed paper (numbers_short.md), не розбіжність; вердикти ті самі (agy/ds_agy_18).
- **ІНШИЙ БУТСТРЕП SEED (не розбіжність)** (main_8.tex:195): original matters by 0.08 [0.01, 0.15] — у тексті `0.08, 0.01, 0.15`, у даних `0.0800, 0.0087, 0.1439`. Межі: 0.15 vs 0.1439. paper HI 0.1451 з власної вибірки; вердикт той самий — інший бутстреп seed paper (numbers_short.md), не розбіжність; вердикти ті самі (agy/ds_agy_18).
- **ІНШИЙ БУТСТРЕП SEED (не розбіжність)** (main_8.tex:220): grid r=0.86 [0.64, 0.97] — у тексті `0.86, 0.64, 0.97`, у даних `0.8625, 0.6545, 0.9715`. Межі: 0.64 vs 0.6545. paper LO 0.644 з власної вибірки; вердикт той самий — інший бутстреп seed paper (numbers_short.md), не розбіжність; вердикти ті самі (agy/ds_agy_18).
- **ІНШИЙ БУТСТРЕП SEED (не розбіжність)** (main_8.tex:220): Q4_K_M r 0.79 [0.54, 0.93] — у тексті `0.79, 0.54, 0.93`, у даних `0.7917, 0.5504, 0.9341`. Межі: 0.54 vs 0.5504. paper LO 0.539 з власної вибірки; вердикт той самий — інший бутстреп seed paper (numbers_short.md), не розбіжність; вердикти ті самі (agy/ds_agy_18).
- NUMBERS.md (24.12) відстає від поточного main_8.tex: D-A14, D-A13 (Llama-2 і BgGPT-7B), D-A12 Q4_K_M, перехід на 11 пар D2 і Qwen3-8B/25 моделей уже внесені в текст, але в NUMBERS.md ще позначені як «відсутнє/застаріле»; нові числа перевірено вище за закритими JSON.
