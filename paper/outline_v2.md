# Outline v2 (SlavicNLP 2027, long paper)

**Working title:** Is a Quantized KV Cache Language-Neutral? Key Precision, Rotation and Ukrainian in llama.cpp

**One sentence.** We report which KV-cache settings of a deployed engine are safe for English and Ukrainian alike and which are not,
and give a check that picks the smallest cache that stays inside a loss budget for every target language.

Numbers: only `results/paper/numbers_v2.json`, through `paper/scripts/build_paper_assets.py` (macros, tables, figure CSVs).
Every claim sentence in `main.tex` ends with a `% Cxx` comment. Page counts are an estimate until the PDF is built.

## Page budget (8 pages; Limitations, Ethics, references and appendix do not count)

| § | section | pages | words | claims | the row's "do NOT claim", as applied |
|---|---|---|---|---|---|
| – | Abstract | 0.25 | 190 | C10 C06 C20 C22 C16 | no "lossless", no "harms users" |
| 1 | Introduction | 1.0 | 600 | C10 C34 C06 C20 C22 | good news first; every Pi number with C35 and C37 beside it |
| 2 | Related work | 0.75 | 500 | C02 | quantization keeps every token, eviction does not; older llama.cpp numbers have no rotation |
| 3 | Setup | 1.1 | 700 | C01 C03 C05 C37 | "always rotates" is false; the simulator is not validated on the first attempt |
| 4 | 8-bit cache: safe in 21 of 22 models | 1.0 | 600 | C10 C11 C13 C34–C37 | not "lossless in every model"; no t-intervals; no speed and loss in one row |
| 5 | 4-bit keys | 1.5 | 850 | C06 C07 C09 C20 C21 C39 C26 C27 | both languages break; not "all Qwen2.5"; the mean was chosen after seeing the table; the failed prediction is reported |
| 6 | Rotation | 0.75 | 450 | C22 C23 C24 | "helps one language, hurts the other": Qwen2.5 only, and both are already broken there |
| 7 | Does the gap grow with the loss? Not established | 0.35 | 220 | C15 C16 C17 | not a thesis, not refuted either |
| 8 | A check per language (E13) | 1.0 | 600 | C10 C12 C13 + E13 | placeholders only; the text survives confirmed / refuted / inconclusive / no verdict |
| 9 | Conclusion | 0.3 | 170 | as above | |
| – | Limitations | – | 450 | AUDIT items 7–10 | no new results here |

## Floats in the main text (5)

1. **Figure 1** Gap R per model, `q8_0/q8_0` against `q4_0/q4_0`, all models (C10, C20). Qwen2.5-1.5B is off the scale at 4 bits and labelled.
2. **Figure 2** Rotation on minus off, Ukrainian and English, 16 models outside Qwen2.5 (C22).
3. **Table 1** Mean, median, model and family intervals per configuration, plus the held-out row (C20, C21; zoo macro).
4. **Table 2** Raspberry Pi 4: speed and memory (C34–C36).
5. **Table 3** Per-language choice: E13 placeholders (S1, S2, S1-V).

## Appendix

- A. Models: which model enters which count (23, 22, 21, 19, 17, 16), family, device, reference check.
- B. Full grid, rotation on and off (all configurations).
- C. Simulator against engine (C03–C05).
- D. Background: ternary cache and simulator (C28–C33). The old story is the motivation, not the centre.
- E. Correlation strata (C15, C16, C18, C19).
- F. Slavic languages beyond Ukrainian (C26, C38) and weight quantization (C27).
- G. Registered rules and their outcomes, amendments, post hoc choices.

## Reviewer attacks (AUDIT 7–10) and where they are answered

| attack | answer |
|---|---|
| tenths of a percent; large numbers from one unusable family | §5 says so first; §8 explains why a check still pays; Limitations |
| 32 windows, no correction, related models, mean picked afterwards | §3 statistics, Table 1 (median, families), §5 "exploratory", held-out models with rules Z1–Z4, Limitations |
| downstream result is a ternary simulator at chance level; 1.5B inconclusive | Appendix D with both results; Limitations: no downstream evidence for llama.cpp types |
| mechanism unknown; other Slavic languages descriptive | §5: published explanation (arXiv:2612.03029), tested by T54, no result yet; Appendix F; Limitations; E13 languages |

## Text that must hold for any outcome

- Held-out models (Z1–Z4): macros `\zooXXX`, each a verdict word plus numbers.
- E13: S1 (confirmed / refuted / inconclusive), S2 (stable / unstable / inconclusive), S1-V (also "no verdict").
- Qwen2.5-3B: a visible note until T54 passes its gates and the claims registry has a row.
