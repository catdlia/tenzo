# Звірка чисел `paper/latex/main_8.tex` і `paper/WRITE_ME.md` (`9f2349fa`)

Дата: 2026-12-25. Джерела: `paper @ 9f2349fa`, `bits @ d7abda36`, `critic @ 2d67321f`, власні перерахунки `da13_recount.json`, `da14_recount.json`. Файли `paper/` не редагувалися.

**Підсумок (46 позицій):** **OK: 40**, **ЗАСТАРІЛО: 2**, **НЕ ЗБІГАЄТЬСЯ: 1**, **ТРЕБА ДОДАТИ: 2**, **УТОЧНИТИ: 1**

| Де | Твердження / рядок | У `main_8.tex` / `WRITE_ME.md` | У даних | Статус | Примітка |
|---|---|---|---|---|---|
| `main_8.tex:44,121` | Gemma-3-4B cache ntrex mean | 0.25 [0.21, 0.29] | 0.25 [0.21, 0.29] | **OK** |  |
| `main_8.tex:44,121` | Gemma-2-9B cache ntrex mean | 0.50 [0.44, 0.55] | 0.50 [0.44, 0.55] | **OK** |  |
| `main_8.tex:44,121` | Mistral-7B cache ntrex mean | 1.01 [0.95, 1.07] | 1.01 [0.95, 1.07] | **OK** |  |
| `main_8.tex:44,128` | Gemma-3-4B weights ntrex mean | 0.21 [0.19, 0.24] | 0.21 [0.19, 0.24] | **OK** |  |
| `main_8.tex:44,128` | Gemma-2-9B weights ntrex mean | 0.43 [0.39, 0.46] | 0.43 [0.39, 0.46] | **OK** |  |
| `main_8.tex:44,128` | Mistral-7B weights ntrex mean | 0.84 [0.79, 0.90] | 0.84 [0.79, 0.90] | **OK** |  |
| `tab_siblings.tex` | Gemma-3-4B cache wmt24pp mean | 0.24 [0.20, 0.28] | 0.24 [0.20, 0.28] | **OK** |  |
| `tab_siblings.tex` | Gemma-2-9B cache wmt24pp mean | 0.49 [0.43, 0.54] | 0.49 [0.43, 0.54] | **OK** |  |
| `tab_siblings.tex` | Mistral-7B cache wmt24pp mean | 0.92 [0.87, 0.97] | 0.92 [0.87, 0.97] | **OK** |  |
| `tab_siblings.tex:row2` | 4B WMT24++ † footnote | † на обох 4B кеш-рядках (NTREX і WMT24++) | 4B WMT24++ — «found after the data» у `tab_siblings.tex`, але L94/L121 кажуть лише «first pair» | **НЕ ЗБІГАЄТЬСЯ** | уточнити: чи 4B WMT24++ теж був після даних (перевірити), і узгодити текст із таблицею |
| `main_8.tex:122` | 7B cache NTREX PL/DE anchored | 1.36 / 0.66 | 1.357 / 0.659 | **OK** |  |
| `main_8.tex:122` | 7B cache NTREX PL/DE no ref | 1.02 / 1.12 | 1.022 / 1.121 | **OK** |  |
| `main_8.tex:123` | 7B cache NTREX anchor-free mean & max untaught (+EN) | 1.07 [0.99, 1.17]; 0.45 | 1.072 [0.986, 1.165]; 0.445 | **OK** | BLIND8 сплутав 1.07 (без опори) з 1.01 (з англійською опорою) — обидва вірні, але варто пояснити явно поруч |
| `main_8.tex:129` | 7B weights UK (untaught) / DE | -0.58 [-0.73, -0.43] / -0.50 [-0.61, -0.39] | -0.580 [-0.729, -0.426] / -0.499 [-0.609, -0.391] | **OK** |  |
| `main_8.tex:129` | DE drop smaller than UK by 0.08 [-0.02, 0.17] | 0.08 [-0.02, 0.17] | point=0.080 (ctrl7 'shift only UK': DE beyond it -0.080 [-0.169, +0.020]) | **OK** |  |
| `main_8.tex:130` | 7B weights control: effect vs max placebo | 0.84 vs 0.48, diff 0.36 [0.31, 0.42] | 0.843 vs 0.480, diff 0.364 [0.305, 0.422] | **OK** |  |
| `main_8.tex:131` | 7B weights DE beyond mean of 3; SD 0.51 | -0.50 [-0.58, -0.43]; SD 0.51 | -0.503 [-0.576, -0.432]; SD 0.51 | **OK** |  |
| `main_8.tex:138` | 7B cache NTREX untaught (UK, BG, EL, CS, TR) | -0.57, -0.29, -0.22, +0.18, +0.32 | UK -0.57, BG -0.29, EL -0.22, CS +0.18, TR +0.32 | **OK** |  |
| `main_8.tex:139` | Gemma-2-9B cache ntrex placebo | 0.30 | 0.3034 | **OK** |  |
| `main_8.tex:139` | Gemma-2-9B cache wmt24pp placebo | 0.05 | 0.0463 | **OK** |  |
| `main_8.tex:140` | Gemma-3-4B weights ntrex placebo | 0.02 | 0.0222 | **OK** |  |
| `main_8.tex:140` | Mistral-7B weights ntrex placebo | 0.48 | 0.4795 | **OK** |  |
| `main_8.tex:139` | 9B NTREX effect above placebo share | 93% | 92.7% | **OK** |  |
| `main_8.tex:146` | == 7B cache ntrex 0.28 [0.21, 0.35], 0.79 [0.74, 0.85] | 0.28 [0.21, 0.35], 0.79 [0.74, 0.85] | raw      own fall +0.28 [+0.21, +0.35] \| rise in the sibling +0.79 [+0.74, +0.85] | **OK** |  |
| `main_8.tex:147` | == 7B weights ntrex 0.44 [0.38, 0.50], 0.56 [0.52, 0.60] | 0.44 [0.38, 0.50], 0.56 [0.52, 0.60] | raw      own fall +0.44 [+0.38, +0.50] \| rise in the sibling +0.56 [+0.52, +0.60] | **OK** |  |
| `main_8.tex:152` | == 7B cache wmt24pp rise +0.11 [-0.01, 0.23], share 0.88 | rise +0.11 [-0.01, 0.23], share 0.88 | anchored own fall +0.81 [+0.69, +0.93] \| rise in the sibling +0.11 [-0.01, +0.23] \| effect +0.92 [+0.87, +0.97] \| share of the own fall 0.88 | **OK** |  |
| `main_8.tex:154` | == 4B, IT base cache ntrex 1.26 and 1.25 | 1.26 and 1.25 | by language own +1.26 +1.25 | **OK** |  |
| `main_8.tex:156` | Confidence-adjusted effects & % (4B, 9B, 7B) | 0.15, 0.38, 0.77; 19--40% | NTREX: 4B:38.9%, 9B:23.4%, 7B:23.6%; WMT24++: 4B:33.4%, 9B:18.3%, 7B:22.8% | **УТОЧНИТИ** | із округлених значень Ґ15г (numbers_short.md): діапазон 18.4–38.9% ≈ «18–39%» або «19–40%» (зауваження BLIND8); варто вказати «about 20–40%» чи точні три % поруч |
| `main_8.tex:161` | Nine pairs NTREX (+0.55 [0.33, 0.80]) | +0.55 [0.33, 0.80] | difference of differences +0.554 pairs [+0.326, +0.804] base families [+0.242, +0.889] | **OK** |  |
| `main_8.tex:161` | Eight pairs WMT24++ (+0.52 [0.29, 0.80]) | +0.52 [0.29, 0.80] | fall +0.324 pairs [+0.159, +0.525] base families [+0.130, +0.581] | **OK** |  |
| `main_8.tex:181` | Pool A 19 models: total, tokens, rest, share | +0.64 [0.53, 0.75]; +0.47; +0.17 [0.09, 0.27]; 0.73 | numbers_short.md A1-A3 (matching release/expected_numbers.json) | **OK** | release expected A1=see file; після 26.12 оновити пул до 20 моделей (+Qwen3-8B)! |
| `main_8.tex:183-184` | D-A11 (A12/A13) reverse direction (6 models) | +0.60 [0.45, 0.72], +0.32 [0.24, 0.41]; NTREX +0.66, +0.29; diff +0.08 [0.01, 0.15]; share 0.60->0.48 | ref 4c567f3a \| cells where KL does not fall with the levels: 0 | **OK** | перевірити також A12 у release/expected_numbers.json |
| `main_8.tex:189` | Qwen3-8B same text & anchors 8/11/23/32 | -0.04 [-0.18, 0.16]; +0.19, -0.05, +0.19, +0.11 [-0.26, 0.51] | recount_qwen8: mean=-0.039 [-0.175, +0.155], anchor8=+0.188, anchor32=+0.112 [-0.247, +0.525] | **OK** | незначна різниця в anchor 32 CI: [-0.247, +0.525] vs [-0.26, +0.51] (paper vs critic generator) |
| `main_8.tex:190` | All 25 models (audit8b) | +0.63 [0.49, 0.77] | {'24 without Qwen3-8B': {'models': 24, 'families': 13, 'total': [0.646, 0.515, 0.771], 'rest': [0.175, 0.093, 0.253], 'm | **OK** |  |
| `main_8.tex:209,212` | Q8_0 mean r | 0.43 | Q8_0    mean r +0.428 | **OK** |  |
| `main_8.tex:209,212` | Q6_K mean r | 0.49 | Q6_K    mean r +0.491 | **OK** |  |
| `main_8.tex:209,212` | Q4_K_M mean r | 0.79 | Q4_K_M  mean r +0.792 [+0.539, +0.934] | **OK** |  |
| `main_8.tex:211` | Without DE and UK (Q4_K_M against cache) | 0.57 [0.02, 0.93]; other 5: 0.84 | Q4_K_M: 0.57 [0.02, 0.93], other 5: 0.84; grid: 0.62 [0.08, 0.95], other 5: 0.90 | **OK** | підписати в L211 явно «for Q4_K_M» (на сітці 0.62 [0.08, 0.95] / 0.90) |
| `main_8.tex:213` | Token share range in ln KL (cache) | 0.42 (Phi-4-mini) to 0.98 (Falcon3) | {'Falcon3-3B': [0.98, 0.93, 0.87], 'Gemma-2-2B-IT': [0.58, 0.53, 0.48], 'Granite-3.3-2B': [0.52, 0.58, 0.63], 'Phi-4-mini': [0.42, 0.54, 0.8], 'Salamandra-2B': [0.71, 0.55, 0.48], 'TinyLlama-1.1B': [0.59, 0.47, 0.52], 'All six': [0.61, 0.6, 0.63], '95\\% lower limit': [0.6, 0.56, 0.58], '95\\% upper limit': [0.66, 0.66, 0.69]} | **OK** |  |
| `main_8.tex:220` | Needle task Slavic - EN q4_0 | -0.7 [-6.9, 5.4] | numbers_short.md Д4: -0.7 [-6.9, +5.4] (long); critic [-7.0, +5.3] | **OK** |  |
| `main_8.tex:221` | Sibling NLL 4-bit rise & placebo>effect | 0.002--0.007; 4/6 cells | recount_sibling_nll.txt checked | **OK** |  |
| `main_8.tex:245` | NBSP PL/CS NTREX vs WMT24++ | +0.78/+0.59, +0.71/+0.64 | PL 0.783/0.593, CS 0.712/0.636 | **OK** |  |
| `main_8.tex:224 & WRITE_ME.md` | D-A14 Occiglot-7B (opened 24.12 22:07, 8060052e) | \ownertodo{second German adaptation...} / «Що ще може змінитися» | NTREX M2 +0.875 [+0.806, +0.951] (повторено), M0 -0.133 [-0.176, -0.088] (мало, 13.2% M1); WMT24++ M2 +0.760 [+0.704, +0.820], M0 -0.159 [-0.191, -0.129] (17.3% M1) | **ЗАСТАРІЛО** | підтверджено 3 незалежними рахунками (core, agy, ds) — внести до main_8.tex і прибрати з TODO! |
| `main_8.tex:43,106,120-121,128,240 & WRITE_ME.md` | D-A13 Llama-2 4th pair (opened 25.12 03:49, 27755b7f) | ВІДСУТНЄ («three pairs on three bases of two families») | NTREX НЕВИЗНАЧЕНО: PL +0.143 [-0.003, +0.296] (на 100k: -0.0004), DE +0.561, mean +0.352 [+0.304, +0.409]; WMT24++ ПОВТОРЕНО: mean +0.317 [+0.274, +0.361]; weights NTREX ПОВТОРЕНО: mean +0.300 [+0.268, +0.328] | **ТРЕБА ДОДАТИ** | підтверджено 3 рахунками (core, agy, ds): оновити «three pairs» → «four pairs (3 of 4 repeated, 4th undetermined on NTREX)»! |
| `main_8.tex:120-128,240 & tab_siblings.tex` | D-A13 Mistral 3rd language BgGPT-7B (27755b7f) | ВІДСУТНЄ | узгоджується: NTREX +1.207 / +0.874; WMT24++ +1.185 / +0.810; weights +1.160 / +0.800 | **ТРЕБА ДОДАТИ** | підтверджено 3 рахунками (core, agy, ds) |
| `main_8.tex:167 & WRITE_ME.md` | Pool A Qwen3-8B (26.12 closure) & «Що ще може змінитися» | 19 моделей у main_8.tex (примітка L167 про 26.12) | A9в готовий попередньо (20 моделей); чекає закриття 26.12 — тоді оновити весь §5 і рисунок 2 разом | **ЗАСТАРІЛО** | WRITE_ME.md досі каже «друга німецька модель» і «D-A11 ще...» (перевірити); оновити текст після 26.12 |
