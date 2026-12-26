# D-A20 independent recount: PLLuM-8B / Krikri-8B on Llama-3.1-8B (T4x2 legacy32)

Raw windows: `origin/agent2/2026-12-24-agy` @ `63f12980` (`results/2026-12-24_agy/da20/`). Own code; core da20 verdict.json not opened before these numbers.
Rule §23 (agy): separately NTREX/WMT24++, L=16, bootstrap 10 000 paired windows seed 0; not repeated first if per-token mean hi < 0.12; repeated if PL per-token lo > 0, EL same-text lo > 0 and EL per-token lo > 0; else undetermined.

## Gates
All gates passed: legacy32, split, two T4 names, kernel_meta commit c3abde3c, empty peaks with target pol_20_613 and valid probe_rows5, ids_group (llama3/krikri), vocab ok, ids overrides, eager<1e-3, same hardware, tokens equal (PLLuM all 8 langs; Krikri eng/pol vs base), KL falling finite, NLL PLLuM pol < base and Krikri ell < base.

## Results

| Corpus | per_token PL | per_token EL | per_token mean | same_text PL | same_text EL | same_text mean | Verdict |
|---|---|---|---|---|---|---|---|
| ntrex | +0.7556 [+0.3519, +1.0854] | +0.5268 [+0.1924, +0.8968] | +0.6412 [+0.5604, +0.7112] | +0.6436 [+0.3628, +0.8827] | +0.9019 [+0.5214, +1.2765] | +0.7727 [+0.6607, +0.8686] | **повторено** |
| wmt24pp | +0.5268 [+0.3466, +0.6629] | +0.5398 [+0.4467, +0.6243] | +0.5333 [+0.4507, +0.5919] | +0.5486 [+0.4483, +0.6585] | +0.8925 [+0.7828, +1.0014] | +0.7205 [+0.6659, +0.7833] | **повторено** |

## Beside

### ntrex

- token bonus EL: +0.371482
- nll_taught_over_base: {"pllum-8b|pol": 0.8883358528108134, "krikri-8b|ell": 0.8352214632566698}
- against base: `pllum-8b|per_token|pol` +0.5384 [+0.1690, +0.8531]; `pllum-8b|same_text|pol` +0.4354 [+0.1846, +0.6579]; `krikri-8b|per_token|ell` +0.1976 [-0.0114, +0.4467]; `krikri-8b|same_text|ell` +0.5743 [+0.3325, +0.8185]
- without English anchor: `per_token` mean +0.5977 [+0.5098, +0.6913], pol +0.5817 [+0.3984, +0.7531], ell +0.6137 [+0.5208, +0.7058]; `same_text` mean +0.7834 [+0.6927, +0.8790], pol +0.5817 [+0.3984, +0.7531], ell +0.9852 [+0.8892, +1.0803]
- placebo largest contrast: `per_token` ukr-deu +0.3355 [+0.2561, +0.4310]; `same_text` ukr-deu +0.3028 [+0.2547, +0.3829]

### wmt24pp

- token bonus EL: +0.385501
- nll_taught_over_base: {"pllum-8b|pol": 0.8982985256825812, "krikri-8b|ell": 0.8523513389200247}
- against base: `pllum-8b|per_token|pol` +0.3958 [+0.2247, +0.5194]; `pllum-8b|same_text|pol` +0.4015 [+0.2860, +0.5154]; `krikri-8b|per_token|ell` +0.2606 [+0.1681, +0.3633]; `krikri-8b|same_text|ell` +0.6569 [+0.5603, +0.7587]
- without English anchor: `per_token` mean +0.5298 [+0.4509, +0.6015], pol +0.5497 [+0.4025, +0.6682], ell +0.5099 [+0.4486, +0.5727]; `same_text` mean +0.7226 [+0.6406, +0.7991], pol +0.5497 [+0.4025, +0.6682], ell +0.8954 [+0.8212, +0.9719]
- placebo largest contrast: `per_token` ukr-tur +0.2830 [+0.2288, +0.3449]; `same_text` ukr-tur +0.3026 [+0.2506, +0.3502]

Overall verdict: **повторено**.

## Збір з core `results/2026-12-22_support/da20/verdict.json @4f0115d3`

Для NTREX і WMT24++ усі поля правила збігаються до 0 (машинна точність): `per_token` і `same_text` (PL, EL,
середнє з межами), `verdict`, `token_bonus_ell`, `token_counts_ell`, `placebo` (усі пари й максимуми),
`against_base`, `without_english`, `nll_taught_over_base`; загальний `verdict=повторено`. Core також має
`peaks_source="probe"` (піки з проби, не з meta) — у нашому перерахунку гейт provenance перевірено через
`kernel_meta.json` commit `c3abde3c` і `probe_rows5.json`.
