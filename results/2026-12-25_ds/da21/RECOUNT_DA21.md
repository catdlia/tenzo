# D-A21 independent recount: Qwen3-8B-DE / Qwen3-8B-FR on Qwen3-8B-Base (T4×2 legacy32)

Raw windows: `agent2/2026-12-24-agy` @ `f3c836d6`, `results/2026-12-24_agy/da21/{qwen3-8b,qwen3-8b-de,qwen3-8b-fr}/windows.csv`.
Own code `recount_da21_pair.py` (no imports of `bits_da21.py` / `bits_da20.py` / `bits_da16.py`); core
`results/2026-12-22_support/da21/verdict.json` (claude/2026-12-22-bits) opened only after our numbers.
Rule PLAN §24 with agy review: separately NTREX and WMT24++, per token, L=16, paired bootstrap 10 000
(windows, `default_rng(0)`, first draw discarded then NTREX/WMT24++ as in the sibling recounts), effects:
`deu = delta(FR,deu) − delta(DE,deu)`, `fra = delta(DE,fra) − delta(FR,fra)`, mean of two;
not repeated first if mean hi < 0.12; repeated if both language lo > 0; else undetermined; overall worst corpus.

## Gate

Cross NLL on WMT24++ (all three models, 9 languages, 32 windows):
`NLL(DE,deu)=25737.547` < `NLL(FR,deu)=42557.306` and `NLL(FR,fra)=24514.999` < `NLL(DE,fra)=49697.866`.
Also: legacy32, split, two T4 GPUs (`Tesla T4`,`Tesla T4`), torch 2.11.0+cu130, transformers 5.14.1,
eager max |dlp| < 1e-3, KL finite and falling with L everywhere, token counts (`fp n`) equal across base/DE/FR
for all languages and corpora. Gates pass.

## Results

| Corpus | Unit | deu | fra | mean | Verdict |
|---|---|---|---|---|---:|
| ntrex | per_token | +0.5727 [+0.4484, +0.6927] | +0.6955 [+0.5579, +0.8445] | +0.6341 [+0.5482, +0.7215] | **повторено** |
| ntrex | same_text | +0.5560 [+0.4587, +0.6575] | +0.7718 [+0.6189, +0.9478] | +0.6639 [+0.5877, +0.7512] | |
| wmt24pp | per_token | +0.5597 [+0.4087, +0.7240] | +0.8303 [+0.7014, +0.9407] | +0.6950 [+0.6132, +0.7773] | **повторено** |
| wmt24pp | same_text | +0.6381 [+0.4790, +0.7914] | +0.8589 [+0.7371, +1.0096] | +0.7485 [+0.6653, +0.8418] | |

Overall verdict: **повторено** (both corpora repeated). Pre-registered label: «CoT-SFT, ~10B tokens».

## Beside

### Without English anchor (`0.5·log2(KL_sibling / KL_own)` at L=16; same for per_token and same_text here)

| Corpus | deu | fra | mean |
|---|---:|---:|---:|
| ntrex | +0.6232 [+0.5012, +0.7404] | +0.7820 [+0.6515, +0.9120] | +0.7026 [+0.6090, +0.7903] |
| wmt24pp | +0.5409 [+0.4321, +0.6585] | +0.9704 [+0.8445, +1.1007] | +0.7557 [+0.6745, +0.8367] |

### Against base (`delta(base) − delta(model)`, both units)

| Corpus | Model/lang | per_token | same_text |
|---|---|---:|---:|
| ntrex | DE on deu | −0.2829 [−0.3984, −0.1598] | −0.4377 [−0.5483, −0.3183] |
| ntrex | FR on fra | −0.0377 [−0.1772, +0.1530] | −0.1883 [−0.3459, +0.0173] |
| wmt24pp | DE on deu | −0.1790 [−0.2930, −0.0642] | −0.3506 [−0.4506, −0.2007] |
| wmt24pp | FR on fra | −0.0306 [−0.1488, +0.1244] | −0.1488 [−0.2712, +0.0150] |

Against-base is descriptive and mixes language with the shared CoT-SFT effect; taught language is not cheaper
than base (intervals negative or including zero).

### NLL ratios

| Corpus | DE_deu / base_deu | FR_fra / base_fra | DE_deu / FR_deu | FR_fra / DE_fra |
|---|---:|---:|---:|---:|
| ntrex | 1.095408 | 1.129823 | 0.562529 | 0.481865 |
| wmt24pp | 1.098100 | 1.097868 | 0.604774 | 0.493281 |

### Placebo (six untaught non-English languages: ukr, pol, ces, bul, tur, ell; max |effect(x)−effect(y)|/2)

| Corpus | per_token max | same_text max |
|---|---|---|
| ntrex | pol-ces +0.1902 [+0.0996, +0.2678] | pol-ces +0.1875 [+0.1070, +0.2578] |
| wmt24pp | ces-bul +0.1169 [+0.0509, +0.1885] | ces-bul +0.1506 [+0.0573, +0.2398] |

## Comparison with core verdict.json @ `claude/2026-12-22-bits`

After own numbers: **0 differences** to machine precision for all requested fields: per_token/same_text
(deu/fra/mean), verdicts, `without_english`, `against_base`, `placebo` (all 15 pairs and maxima), `nll_ratios`,
overall verdict. Model order and gate checks match.
