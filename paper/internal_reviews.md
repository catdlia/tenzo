# Internal reviews of the draft, 2026-12-21

Two AI reviewers with empty context read a text export of the draft (no title, no abstract) and the two figures:
**M** = strict methodologist, **S** = specialist in Slavic languages. Remarks are shortened. They are not peer reviews.
Scores: M soundness 3/5, clarity 4/5; S relevance 3, soundness 3, clarity 3.

**Update, 21 December, second pass:** M1, M2, M9, M11, S4 and S14 are closed: the missing registry rows are C40-C60, all registered rules are printed in the appendix, the licences are in `DATA_LICENSES.md`. Counts quoted below are those of the first pass; Qwen2.5-0.5B and 3B and OLMo-2-1B without rotation were added later (neutral: 21 of 24; damaged cells: 5 of 6).

Status: **fixed** (text), **partly**, **data** (needs new data or a new analysis of committed scores), **owner** (decision or registry row needed), **declined**.

## Methodologist

| # | Remark | Status | What was done |
|---|---|---|---|
| M1 | Section 7 cites 3 of 14 damaged cells with a gap, but the printed grid with rotation off shows 5 of 5 | fixed, owner | The text gives both counts and explains the split: 5 of 5 with rotation off (3 models), 0 of 11 with rotation on (all Qwen3-8B). The 5 of 5 has no row in claims_v2.md; a visible mark is in the PDF |
| M2 | The neutrality margin 0.2 pp is as large as the 4-bit gap called "slightly more" | fixed, owner | The text says the margin is our choice and that the median 4-bit gap is also small by it; counts within the band added (21/22, 12/21, 2/22), with a visible mark for the missing registry row |
| M3 | "Neutral would be the wrong word" for Qwen2.5-1.5B also applies to three of the 21 models | fixed | Sentence removed; three detectable but in-band gaps are stated |
| M4 | Taking the smallest passing configuration out of many weakens the 95% bound | fixed, data | "Reduces false passes but does not remove them"; confirmation on other text is advised. No correction over configurations was computed |
| M5 | The arg min is not unique | fixed | The tie rule (smaller worst upper bound, then rotation on) is stated; checked against Section 7 of the E13 plan and `choose_quality` in the tool: same rule |
| M6 | The leading example passes the tool's own budget | fixed | The examples are read against 0.5%; only OLMo-2-1B is above it with the whole interval |
| M7 | "No violations" does not mean that English is enough | fixed, owner | Text rewritten, row "unresolved" added to the table. **The E13 report has to supply this count** |
| M8 | Text around pending results fails for some outcomes; the two conditions of the 4-bit rule overlap | fixed | Claims limited to the first 19 models, result slots in abstract, introduction, conclusion; the overlap is disclosed. If Qwen2.5-3B collapses, Section 5.1 and the model counts must be updated by hand |
| M9 | Registered analyses without outcomes look like selective reporting | partly, owner | They are listed with a visible TODO. **They must be recomputed and printed before submission** |
| M10 | The mean depends on a few models; 12 families | fixed | Computed (C61): no left-out family removes the gap. But the gap does not repeat on 48 other windows (C62); printed next to the claim |
| M11 | Excluding the healthy Qwen2.5 models is a choice after seeing data | fixed | Said so; mean and median with both included are printed (+0.23, +0.09, 21 models) |
| M12 | The gap may depend on dividing by each language's own baseline | fixed | Computed (C63): the sign holds per character and per window; per token the interval includes 0. Not independent evidence, the Ukrainian baseline is higher in all 19 models |
| M13 | Negative losses are not discussed | fixed | Explained in the setup and in Section 5 (Gemma-3-12B-IT) |
| m1 | Rotation harms English in Gemma-2-9B-IT | fixed | Numbers of both languages printed |
| m2 | OLMo-2-1B neutrality was applied after the fact | fixed | Said in Section 4 |
| m3 | Collapse threshold was fixed after the first case | fixed | Moved to the main text |
| m4 | Correlation with families gives 3 of 4, shown only in the appendix | fixed | In Section 7 |
| m5 | Speed columns come from different sessions | fixed | Among the four limits |
| m6 | No chance expectation for the count of single intervals | fixed | "about one would by chance" (2.5% of 19 is 0.5 on the upper side) |
| n1 | 158 and 73 cells against 94 and 67 in the tables | fixed | Composition explained: a q5_1 pair, repeated runs on a second device, Qwen3-8B with the start token |
| n2 | Keys at 4 bits with values at 8 appear in no table | fixed | Column added to the four grid tables |
| n3 | Process peak falls by twice the cache saving | fixed | Explained as a probable copy of the state, marked as not measured |
| n4 | 2.50 does not follow from the rounded speeds; 4K range uses unshown types | fixed | Both noted |
| n5 | Conclusion quotes +0.11 (keys only), introduction +0.08 | fixed | One number, +0.08, configuration named |
| w | Slogans, "looks perfect", undefined "cell", "gap", "neutral" | fixed | Reworded and defined at first use |

## Slavic-languages specialist

| # | Remark | Status | What was done |
|---|---|---|---|
| S1 | The average mixes models that know Ukrainian with models that do not | fixed | Computed (C64, C65): no detectable difference between the groups; intervals are wide |
| S2 | The flagship example passes the tool's budget | fixed | See M6 |
| S3 | Gemma-2-9B-IT contradicts the rotation text | fixed | See m1; confirmed in the number file |
| S4 | Adapted models are not discussed; "matches the Ukrainian result" is wrong | fixed, owner | Per-model numbers given without a conclusion, with a pointer to the unreported registered comparison and a visible mark; the Bulgarian sentence corrected; the 9B MamayLM named as the second model whose gap widens |
| S5 | Text around the TODOs | fixed | See M8 |
| S6 | "Language-neutral" claims more than one pair can show | fixed | "neutral between English and Ukrainian" |
| S7 | Relative metric hides token counts | fixed | See M12 |
| S8 | A smaller cache is worth more to a language with more tokens | fixed | Added in Related Work |
| S9 | The larger effect, weight quantization, is hidden in the appendix | fixed | The Q3_K_M range is now in Limitations, in the main text; a separate paragraph did not fit |
| S10 | NTREX is also translated from English | fixed | Said in the tool section; original Ukrainian text needs data |
| S11 | No results per Slavic language | fixed | Table in the appendix (C66, C67): no average gap at q4_0/q4_0 is detectable in any of the five languages |
| S12 | Tokenization, morphology and script are not separated | partly, data | Confounding stated; scripts and families of the test languages named. No analysis by tokens per word |
| S13 | "Multilingual base", "size that people run locally", "Bulgarian only", "five languages" | fixed | Corrected |
| S14 | Token ids can be decoded into text | fixed, owner | Sentence rewritten; **licences of FLORES-200 and NTREX-128 not checked** |
| S15 | FLORES citation mixes the 2022 report with another DOI | fixed | DOI removed, the arXiv report is cited |
| S16 | Windows may join articles; FLORES may be in training data; Belebele uses FLORES passages | fixed | All three stated |
| S17 | Name Polish and Czech models | declined | No space, and no checked citation |
| S18 | Give the exact command | fixed | In the conclusion |
| S19 | Mark adapted models and note the missing OLMo-2-1B in the figures | declined | The table of models carries this |

## Still open for the owner

1. The final text: `AUTHOR_GUIDE_UK.md`.
2. (closed 2026-12-22) M10, M12, S1, S11 are computed, C61 to C67. **New problem found on the way, C62:** for the same 12 models the average gap is +0.24 pp on the 32 main windows and +0.02 pp on 48 other windows of FLORES. The statement "a 4-bit cache costs Ukrainian more" is not established for the average model.

## Questions for the owner, 22 December (no answer needed to continue)

1. "Equal Tokens, Unequal Losses" (openreview.net/forum?id=57mHZnnuEe): please open it signed in. Does it quantize the cache, or only drop tokens? Which languages?
2. If the bits thesis is not confirmed: a 4-page short paper (recommended) or 8 pages?
3. Should "confirmed" require sentences outside the first 32 windows? `paper/outline_v3.md` assumes yes.
4. (closed 2026-12-22) 0.328 / 0.170 % was the coordinator's error: Qwen3-8B with an extra first token and mixed weight types. Correct: 0.298 / 0.150 %, 14 models, composition in `results/2026-12-20_e13/ratio_4bit` (branch `claude/2026-12-20-e13`).
5. The candidate thesis "an English-only check is the best case" fails per token in Apertus-8B and Qwen2.5-1.5B. Is "English understates the loss on the same content" strong enough for you as the main thesis?

## New limitation found on 22 December

The bits study (amendment B-A1, `replicates_4windows.json` in its branch) ran the same cell twice with a disturbance of the embeddings of 1e-7. With q4_0 the log probability of a token then changes by 0.03 at the median (OLMo-2-1B, 4 windows, simulator). So one run is one realization of the quantization noise. They attribute it to the first token (BOS), which all windows share; a bootstrap over windows does not see such an error. **It applies to our 4-bit intervals too:** each cell of ours is one run with one fixed rotation. How large it is for a mean over 32 windows in the engine is not measured. To do for the author: one sentence in Limitations. No number of ours changes.

**22.12, 17:05, питання власнику.** Falcon3 показав, що думка варіанта Г правильна лише за однакової кількості токенів на символ. Чи лишати її головною в такому довшому вигляді, чи перенести в центр сам вимір доплати за мовами (слабка версія), а зв'язок подати як пояснення? Рекомендація: друге, якщо пари D2 не підтвердяться.

**22.12, вечір, питання власнику.** (1) [**вирішено 22.12, 19:32: прийнято**] Чи приймаєте другий шлях до 8 сторінок, `CRITERION_PROPOSAL.md`? Краще до чисел `fix`. (2) Коли відкривати патч для llama.cpp: до рішення рецензентів він може видати авторів. Рекомендація: після рішення, а в статті анонімний архів.

**22.12, 18:05, питання власнику.** (1) Назва для кожного з трьох кінців: `titles.md`, рекомендовані виділено. (2) Якщо однаковий шум і ваги дадуть той самий нахил, чи згодні перенести центр статті з кешу на загальну закономірність (`variant_general.md`)? Рекомендація: так, але розмір лишається за чинним правилом.

**22.12, 22:34, питання власнику.** Л4 (план зберігає 80 % виграшу) не каже, як зводити мови. Я взяв суворіше: кожна з UK, PL, CS, BG окремо. На першій моделі це не виконується для UK (76 %) і BG (74 %). М'якше прочитання (середнє мов) виконується. Чи лишаємо суворе? Рекомендація: так, бо числа однієї моделі вже видно.

**23.12, 02:25, питання власнику.** Дослід із вагами за нашим рахунком вдався. Якщо N2 (critic) теж узгодиться, чи ставимо в центр статті обидва види стиснення? Рекомендація: так, але словами «кеш і ваги», а не «будь-яке стиснення».

**23.12, 03:19, питання власнику (форма Б).**
1. **ВИРІШЕНО 23.12, 13:57: так.** Чи приймаєте правило 8 сторінок для форми Б (`CRITERION_B_PROPOSAL.md`)? Рекомендація: так, і до чисел D-A7.
2. Чи знімаємо для форми Б умову N2? Рекомендація: так, бо теза вужча. Слова «будь-яке збурення» лишаються забороненими.
3. Чому це для SlavicNLP: варіант «зручний дослід» чи «користувачі»? Рекомендація: перший.

**23.12, 17:35, питання власнику (форма В, `SHAPE_23.md`).** Чи приймаєте додаткову умову для В: 8 сторінок лише за Б1-Б4 без змін і «братів» для ваг «повторено» (core_9)? Рекомендація: так, і до чисел core_9. Основною до D-A7 лишається Б.

**ВИРІШЕНО 23.12, 21:36: так.** **23.12, 18:44, уточнення до питання про форму В.** «Брати» для ваг тепер міряють на двох парах, 4B і 9B. Пропозиція: в одній «повторено», у другій не «не повторено» (так само, як у Б2). Записано до чисел.

**23.12, 18:55, питання власнику.** Посилання на код за подвійного сліпого рецензування: потрібна анонімна копія репозиторію без імен, шляхів і історії комітів. Хто її робить і де? Рекомендація: анонімний архів як додаток до подачі, публічне посилання після рішення.

**23.12, 22:27, питання власнику.** Б1-Б4 виконано, 8 сторінок дозволено.
1. Писати 8 чи 4? **Рекомендація (22:44): 4 сторінки.** Четверте коло модельних рецензій: 4 з 4 вважають коротку сильнішою (3.25 проти 2.75). План: `paper/outline_4.md`.
2. Назва: лишити «Same Text, Higher Price: Compressing Weights and Cache across Languages»? Рекомендація: так, якщо анотація називає Q4_K_M і моделі до 4 млрд.
3. Зняття N2 для форми Б досі без прямої відповіді. Рекомендація: зняти.
