# D-A9 independent recount from raw llama.cpp Q4_K_M and cache windows.csv

Source: `origin/claude/2026-12-22-bits` @ `1c5df35b`; GGUF dirs `results/2026-12-22_support/gguf/<model>.cuda/`, cache `results/2026-12-22_bits/data/<model>.<legacy32|fp32>/windows.csv` (rotation 0, as in D-A7). Own code; no imports of bits_*.py; gguf_second.json not opened before these numbers.
Rule §14: r Pearson within model between delta_GGUF(Q4_K_M)=½·log2(KL_lang/KL_eng) and delta_cache(L=16 crossing delta vs own English), 7 languages, mean over 6 models; paired window bootstrap 10 000 (D-A7 seed order: second NTREX draw of default_rng(0)), model resample seed 6.

## Gates
All six `meta.json` gates pass=true: eurollm-1.7b (EuroLLM, 0 cuda), gemma-3-4b-pt (Gemma-3, 0,1 cuda), llama-3.2-3b (Llama-3, 0 cuda), olmo-2-1b (OLMo-2, 0 cuda), qwen3-1.7b (Qwen3, 0 cuda), smollm3-3b (SmolLM3, 0 cuda)

## Result

- **r = +0.774908 [+0.392063, +0.968715]**
- **r different windows = 0.724321**
- **Verdict: невизначено**

| Модель | r | Spearman |
|---|---|---|
| eurollm-1.7b | +0.9814 | +0.9643 |
| gemma-3-4b-pt | +0.9876 | +1.0000 |
| llama-3.2-3b | +0.8825 | +0.8214 |
| olmo-2-1b | +0.9302 | +0.7857 |
| qwen3-1.7b | -0.1099 | +0.2857 |
| smollm3-3b | +0.9777 | +0.9286 |

## Per-language delta (points)

| Модель | Мова | delta_GGUF Q4_K_M | delta_cache L=16 |
|---|---|---|---|
| eurollm-1.7b | deu | +0.0093 | +0.0716 |
| eurollm-1.7b | ces | +0.0399 | +0.0888 |
| eurollm-1.7b | pol | +0.0009 | +0.0629 |
| eurollm-1.7b | bul | +0.0105 | +0.0683 |
| eurollm-1.7b | ukr | -0.0182 | +0.0557 |
| eurollm-1.7b | tur | +0.0537 | +0.1015 |
| eurollm-1.7b | ell | -0.1171 | -0.0811 |
| gemma-3-4b-pt | deu | +0.1582 | +0.1027 |
| gemma-3-4b-pt | ces | +0.1710 | +0.1332 |
| gemma-3-4b-pt | pol | +0.0885 | +0.0550 |
| gemma-3-4b-pt | bul | +0.0380 | -0.0601 |
| gemma-3-4b-pt | ukr | +0.0449 | -0.0508 |
| gemma-3-4b-pt | tur | +0.1427 | +0.0773 |
| gemma-3-4b-pt | ell | -0.1078 | -0.2113 |
| llama-3.2-3b | deu | +0.1651 | +0.1813 |
| llama-3.2-3b | ces | +0.2860 | +0.3458 |
| llama-3.2-3b | pol | +0.1821 | +0.2601 |
| llama-3.2-3b | bul | +0.2628 | +0.3689 |
| llama-3.2-3b | ukr | +0.2315 | +0.2790 |
| llama-3.2-3b | tur | +0.3104 | +0.3239 |
| llama-3.2-3b | ell | +0.1614 | +0.2107 |
| olmo-2-1b | deu | +0.2373 | +0.1213 |
| olmo-2-1b | ces | +0.4333 | +0.2285 |
| olmo-2-1b | pol | +0.4105 | +0.2372 |
| olmo-2-1b | bul | +0.2953 | +0.1137 |
| olmo-2-1b | ukr | +0.2863 | +0.1550 |
| olmo-2-1b | tur | +0.4119 | +0.1841 |
| olmo-2-1b | ell | +0.1379 | -0.0593 |
| qwen3-1.7b | deu | -0.0605 | +0.1198 |
| qwen3-1.7b | ces | -0.0454 | +0.1860 |
| qwen3-1.7b | pol | -0.0441 | +0.2622 |
| qwen3-1.7b | bul | -0.0725 | +0.2388 |
| qwen3-1.7b | ukr | -0.1352 | +0.1828 |
| qwen3-1.7b | tur | +0.0798 | +0.2794 |
| qwen3-1.7b | ell | -0.4057 | +0.2686 |
| smollm3-3b | deu | -0.0976 | -0.0716 |
| smollm3-3b | ces | +0.7069 | +0.7007 |
| smollm3-3b | pol | +0.4310 | +0.5185 |
| smollm3-3b | bul | +0.3555 | +0.4643 |
| smollm3-3b | ukr | +0.5075 | +0.5152 |
| smollm3-3b | tur | +0.7526 | +0.6199 |
| smollm3-3b | ell | -0.1523 | -0.1071 |

## Збір з core `results/2026-12-22_support/gguf_second.json @1c5df35b`

Усі поля правила збігаються до 0 (машинна точність): `r` point/lo/hi, `by_model` (6 значень), `spearman` (6 значень),
`r_different_windows` і вердикт `невизначено`; список моделей той самий. Core-файл відкрито лише після власного розрахунку.
