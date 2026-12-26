# D-A19 independent recount: 9B and 7B sibling pairs under rotations 0/1/2

Raw windows: cloud `cd3431cb` (9B rot0 core_da18; rot1/2 both pairs core_da19) and `origin/claude/2026-12-22-bits` @3a75ff92 (7B rot0 support/data legacy32). Own code; core da19 verdict not opened before these numbers.
Rule §15 per rotation/corpus: delta(L=16) crossing vs own English; mean of pair contrasts; not repeated if mean hi < 0.12; repeated if both language lower bounds > 0; else undetermined. Bootstrap 10 000 paired over windows, seed 0.

## Gates
All gates passed: rotation meta (0/0 and (k,0)), eager <1e-3, ids_group per pair, exact hardware (9B same A100-SXM4-40GB/torch/transformers; 7B exact NVIDIA L4, rot1/2 identical), KL strictly falling, identical fp token counts across both models and rotations for eng + pair languages.

## Pair 9b

Models: {'mamaylm-9b': 'ukr', 'bggpt-9b': 'bul'}; overall stability: **стійко до обертання**; max|effect(k)-effect(0)| = 0.0459.

### ntrex — стійко до обертання

| Rot | langA (95% CI) | langB (95% CI) | mean (95% CI) | Verdict |
|---|---|---|---|---|
| 0 | +0.4627 [+0.3814, +0.5365] | +0.5018 [+0.4196, +0.5895] | +0.4822 [+0.4339, +0.5325] | **повторено** |
| 1 | +0.4157 [+0.3303, +0.5020] | +0.5601 [+0.4601, +0.6626] | +0.4879 [+0.4363, +0.5410] | **повторено** |
| 2 | +0.4603 [+0.3857, +0.5398] | +0.5242 [+0.4439, +0.6094] | +0.4922 [+0.4409, +0.5506] | **повторено** |

- mean three rotations: +0.4874 [+0.4459, +0.5315]
- max|effect(k)-effect(0)|: rot1 = 0.0056, rot2 = 0.0100

### wmt24pp — стійко до обертання

| Rot | langA (95% CI) | langB (95% CI) | mean (95% CI) | Verdict |
|---|---|---|---|---|
| 0 | +0.4993 [+0.4320, +0.5910] | +0.4775 [+0.3847, +0.5713] | +0.4884 [+0.4337, +0.5526] | **повторено** |
| 1 | +0.4500 [+0.3869, +0.5209] | +0.4508 [+0.3741, +0.5445] | +0.4504 [+0.4075, +0.5043] | **повторено** |
| 2 | +0.5046 [+0.4103, +0.6062] | +0.3803 [+0.3197, +0.4478] | +0.4424 [+0.4008, +0.4852] | **повторено** |

- mean three rotations: +0.4604 [+0.4203, +0.5083]
- max|effect(k)-effect(0)|: rot1 = 0.0380, rot2 = 0.0459

## Pair 7b

Models: {'bielik-7b': 'pol', 'leolm-7b': 'deu'}; overall stability: **стійко до обертання**; max|effect(k)-effect(0)| = 0.0399.

### ntrex — стійко до обертання

| Rot | langA (95% CI) | langB (95% CI) | mean (95% CI) | Verdict |
|---|---|---|---|---|
| 0 | +1.3568 [+1.2340, +1.4719] | +0.6587 [+0.5387, +0.7964] | +1.0078 [+0.9462, +1.0724] | **повторено** |
| 1 | +1.3061 [+1.1651, +1.4372] | +0.7080 [+0.5628, +0.8657] | +1.0070 [+0.9353, +1.0765] | **повторено** |
| 2 | +1.2675 [+1.0998, +1.4308] | +0.6840 [+0.5446, +0.8425] | +0.9757 [+0.9166, +1.0374] | **повторено** |

- mean three rotations: +0.9968 [+0.9406, +1.0533]
- max|effect(k)-effect(0)|: rot1 = 0.0007, rot2 = 0.0320

### wmt24pp — стійко до обертання

| Rot | langA (95% CI) | langB (95% CI) | mean (95% CI) | Verdict |
|---|---|---|---|---|
| 0 | +1.3545 [+1.2001, +1.5061] | +0.4850 [+0.3164, +0.6566] | +0.9198 [+0.8715, +0.9705] | **повторено** |
| 1 | +1.2852 [+1.1476, +1.4058] | +0.5061 [+0.3742, +0.6566] | +0.8956 [+0.8376, +0.9556] | **повторено** |
| 2 | +1.3888 [+1.2550, +1.5152] | +0.3710 [+0.2606, +0.4904] | +0.8799 [+0.8122, +0.9511] | **повторено** |

- mean three rotations: +0.8984 [+0.8442, +0.9553]
- max|effect(k)-effect(0)|: rot1 = 0.0242, rot2 = 0.0399


## Збір з core `results/2026-12-22_support/da19/verdict_rot_{9b,7b}.json @3a75ff92`

Обидві пари: усі поля `rotations` (`langA`, `langB`, `mean`, точки й 95% CI), `comparisons` (`max_abs_diff_vs_rot0`,
`abs_point_diff_langA`, `abs_point_diff_langB`, `mean_three`, `diff_vs_rot0` з межами), `stability` по кожному
корпусу й загальний, `rot0_version_differences_logged` (7b: порожній) — 0 розбіжностей (машинна точність).
