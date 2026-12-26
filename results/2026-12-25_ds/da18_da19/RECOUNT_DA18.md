# D-A18 independent recount from raw windows.csv

Source: `origin/claude/2026-12-19-colab` @ `f00f0a09` (`results/2026-12-22_req/core_da18/`). Own code; core verdict not opened before these numbers.
Measure: no_anchor = 0.5·log2(KL16_base(taught)/KL16_model(taught)) on u16 per token (no clipping); with_anchor = delta16(base) − delta16(model) (crossing delta vs own English L=16, levels 8..64, clip [−1,2]); paired window bootstrap 10 000, default_rng(0), row 0 full sample.

## Gates
- Passed: eager<1e-3, rotation (0,0), ids_group=gemma2, KL strictly falls, token counts equal across all four models (both corpora, all 8 languages), same hardware: (('NVIDIA A100-SXM4-40GB',), 'NVIDIA A100-SXM4-40GB', '2.14.1+cu130', '5.14.1').
- NLL gate WMT24++ (NLL per token): {"pretrained_eng": 2.8919534945510477, "instruct_eng": 3.1601654281529217, "mamaylm_ukr": 1.9297431813643928, "instruct_ukr": 2.2590924433925914, "bggpt_ukr": 2.39300863978457, "bggpt_bul": 2.0287530482966116, "instruct_bul": 2.4045701673208666, "mamaylm_bul": 2.4369552236437695, "checks": {"pretrained_eng_lt_instruct_eng": true, "mamaylm_ukr_lt_instruct_ukr": true, "mamaylm_ukr_lt_bggpt_ukr": true, "bggpt_bul_lt_instruct_bul": true, "bggpt_bul_lt_mamaylm_bul": true}, "ok": true, "ratios_model_over_pretrained": {"mamaylm-9b|ukr": 0.9237387245771094, "bggpt-9b|bul": 0.9261964127477079}}

## 8 cells (2 bases × 2 models × 2 corpora)

| Corpus | Base | Model | Taught | no_anchor [95% CI] | with_anchor [95% CI] | Verdict |
|---|---|---|---|---|---|---|
| ntrex | pretrained | mamaylm-9b | ukr | +0.0821 [+0.0079, +0.1615] | +0.3169 [+0.2260, +0.4140] | **подешевшала** |
| ntrex | pretrained | bggpt-9b | bul | +0.1216 [+0.0637, +0.1819] | +0.3528 [+0.2664, +0.4423] | **подешевшала** |
| ntrex | instruct | mamaylm-9b | ukr | +0.1250 [+0.0495, +0.2046] | +0.1816 [+0.0802, +0.2660] | **подешевшала** |
| ntrex | instruct | bggpt-9b | bul | +0.2029 [+0.1413, +0.2666] | +0.2583 [+0.1332, +0.3934] | **подешевшала** |
| wmt24pp | pretrained | mamaylm-9b | ukr | +0.0559 [+0.0237, +0.0858] | +0.3477 [+0.3032, +0.3932] | **подешевшала** |
| wmt24pp | pretrained | bggpt-9b | bul | +0.0618 [-0.0029, +0.1223] | +0.2986 [+0.2455, +0.3546] | **не встановлено** |
| wmt24pp | instruct | mamaylm-9b | ukr | +0.2060 [+0.1371, +0.2902] | +0.1838 [+0.0775, +0.2834] | **подешевшала** |
| wmt24pp | instruct | bggpt-9b | bul | +0.2470 [+0.1543, +0.3315] | +0.1547 [+0.0579, +0.2442] | **подешевшала** |

## Sibling 9B pair on this card (A100)

| Corpus | ukr (95% CI) | bul (95% CI) | mean (95% CI) | Verdict |
|---|---|---|---|---|
| ntrex | +0.4627 [+0.3814, +0.5365] | +0.5018 [+0.4196, +0.5895] | +0.4822 [+0.4339, +0.5325] | **повторено** |
| wmt24pp | +0.4993 [+0.4320, +0.5910] | +0.4775 [+0.3847, +0.5713] | +0.4884 [+0.4337, +0.5526] | **повторено** |

## Combined (worst corpus) and summary

- pretrained: {"mamaylm-9b": "подешевшала", "bggpt-9b": "не встановлено"}
- instruct: {"mamaylm-9b": "подешевшала", "bggpt-9b": "подешевшала"}
- summary: **лише в mamaylm-9b**

## Збір з core `results/2026-12-22_support/da18/verdict.json @4ba203c8`

Усі 8 клітинок (`no_anchor`, `with_anchor`: точки й обидві 95% межі), усі вердикти, «брати» 9B на цій карті
(`ukr`, `bul`, `mean`, CI, вердикт), combined `verdicts_pre` / `verdicts_inst` і `summary_pre` збігаються
з core verdict до 0 (машинна точність). Core також має `sibling_l40s` (обидва корпуси «повторено») і
`sibling_verdict_disagrees=false`; на A100 «брати» теж «повторено» на обох корпусах.

## Сліпий перевірник гейтів

`results/2026-12-25_ds/da18_da19/verify_da18_da19_gates.py da18` на розгорнутих із `f00f0a09` meta/CSV:
PASS усі 9 гейтів (dirs, eager, rotation, ids_group, hardware, shape, kl_falling, tokens, nll_gate), `RESULT: PASS`;
`verify_da18_da19_gates.py selftest` — 32/32 PASS. Числа KL/NLL перевірником не друкувалися.
