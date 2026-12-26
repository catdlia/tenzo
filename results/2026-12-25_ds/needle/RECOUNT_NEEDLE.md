# D-A needle (long, part 2, L3/L4): independent recount

Data (only `scores.csv`, rows `*_f16` and `*_q4_0`, column `official`):

- Llama-3.1-8B — `origin/claude/2026-12-22-long` @ `56285dfa`,
  `results/2026-12-22_long/data/cure_llama-3.1-8b/scores.csv`
- Qwen2.5-7B — `origin/claude/2026-12-22-long` @ `56285dfa`,
  `results/2026-12-22_long/data/needle_qwen2.5-7b/scores.csv`
- Gemma-3-4B — `origin/claude/2026-12-22-bits` @ `f523d22c`,
  `results/2026-12-22_support/needle/data/needle_gemma-3-4b/lane{0,1}/scores.csv`

Rules: `results/2026-12-22_long/PLAN.md` @`56285dfa`, section 2 (L3, L4),
section 13 (L-A6, replaces L4 conditions of L-A1), and the 24.12 07:20 amendment
(floor model, per-model L3, non-floor Γ as description). Own code in
`recount_needle.py`; core `needle.json` was not opened before these numbers.
Bootstrap: 10 000 draws by context number 0..99, one shared draw across all
languages, models, conditions and question types; CI = percentile 2.5/97.5,
seed 0. Main measure = ½·accuracy(MK) + ½·accuracy(MV), except Gemma-3-4B where
only MK is used (per L-A1 item 13). Logit `ln((x+0.005)/(1.005−x))`, computed
separately for MK and MV and then averaged. Γ (fraction) is the difference in
loss fraction `1 − acc(q4_0)/acc(f16)` between the Slavic mean (PL, UK, CS) and EN.

## Checks

- Each of the 8 (model, language) cells has 100 contexts × 6 questions = 600 rows
  per condition (MK 4, MV 1, NONE 1); NONE excluded from the main measure.
- Contexts are numbered 0..99 in every file, and the same bootstrap indices are
  applied to all models, languages, conditions and types.
- All `official` values are 0/1.

## L3 — q4_0 minus f16 in main measure (percentage points)

| Models | Δ, в. п. [95 %] | L3 verdict |
|---|---|---:|
| **All 3 (rule)** | **−28.56 [−29.82, −27.29]** | **підтверджено** |
| Llama-3.1-8B | −2.50 [−4.66, −0.25] | підтверджено |
| Qwen2.5-7B | −81.31 [−83.78, −78.78] | підтверджено (на підлозі) |
| Gemma-3-4B (MK only) | −1.88 [−3.50, −0.31] | невизначено |
| Without Qwen2.5-7B (mean of Llama+Gemma; description) | −2.19 [−3.56, −0.81] | підтверджено |

Rules: confirmed if upper < 0 and mean ≤ −2 pp; "зниження менше за 2 в. п." if
lower > −2 pp; otherwise undetermined. Qwen2.5-7B is marked "на підлозі, про
мови не інформативна" (retained fraction 0 %; q4_0 has 0 % in all four languages).

## L4 — Slavic (PL, UK, CS) minus EN

Γ points = mean Slavic `(f16 − q4)` minus EN `(f16 − q4)`; Γ logits = same on
logit scale; Γ fraction = same on loss fraction `1 − q4/f16`.

| Models | Γ points, в. п. [95 %] | Γ logits [95 %] | Γ fraction [95 %] | L4 verdict |
|---|---:|---:|---:|---|
| **All 3 (rule)** | **−1.47 [−3.92, +0.99]** | **−0.262 [−0.479, −0.070]** | **+0.0104 [−0.0107, +0.0313]** | **залежить від шкали** |
| Without Qwen2.5-7B (description) | +0.92 [−1.73, +3.65] | −0.038 [−0.282, +0.197] | +0.0155 [−0.0160, +0.0469] | невизначено |
| Llama-3.1-8B (description) | +3.00 [−1.17, +7.33] | +0.150 [−0.231, +0.491] | +0.0408 [−0.0093, +0.0928] | — |
| Qwen2.5-7B (on floor; description) | −6.25 [−10.83, −1.50] | −0.710 [−1.113, −0.382] | 0.0000 [0.0000, 0.0000] | — |
| Gemma-3-4B (description) | −1.17 [−4.33, +1.83] | −0.226 [−0.536, +0.066] | −0.0098 [−0.0466, +0.0248] | — |

Rule verdict for all 3 (unchanged, includes the floor model):
- confirmed requires points lower > 0 and mean ≥ 2 pp, **and** logits lower > 0,
  **and** fraction lower > 0 → not met;
- "різниця менша 2 в. п." requires points upper < 2 pp **and** fraction upper
  < 0.025 → fraction upper is +0.0313 > 0.025, not met;
- result: **залежить від шкали**. The scales disagree on the sign (points
  −1.47 pp, logits −0.262, fraction +0.0104 / +1.04 pp): points alone would say
  "less than 2 pp" (upper +0.99 < 2 pp), but the fraction upper bound +0.0313
  exceeds 0.025, so the rule verdict is "depends on the scale". The rule verdict
  is reported as is; Γ for non-floor models (Llama, Gemma) and everything without
  Qwen2.5-7B is description only. For the description without Qwen2.5-7B, the L4
  label is **невизначено**: points themselves say nothing (CI +0.92 [−1.73,
  +3.65] spans 0 and upper > 2 pp), per core/paper `needle_nofloor.json`.

## Per-language detail

| Model | Lang | f16 | q4_0 | Δ, в. п. [95 %] | retained q4/f16 | logit decline |
|---|---|---:|---:|---:|---:|---:|
| Llama-3.1-8B | en | 0.9012 | 0.8988 | −0.25 [−3.12, +2.62] | 0.9972 | +0.0741 |
|  | pl | 0.8725 | 0.8387 | −3.38 [−6.50, −0.25] | 0.9613 | +0.3064 |
|  | uk | 0.8525 | 0.8575 | +0.50 [−3.50, +4.63] | 1.0059 | +0.0643 |
|  | cs | 0.7013 | 0.6325 | −6.88 [−13.00, −0.87] | 0.9020 | +0.3015 |
| Qwen2.5-7B | en | 0.8600 | 0.0000 | −86.00 [−90.12, −81.62] | 0.0000 | +7.6570 |
|  | pl | 0.8788 | 0.0000 | −87.88 [−91.88, −83.62] | 0.0000 | +7.4221 |
|  | uk | 0.7700 | 0.0000 | −77.00 [−82.00, −72.00] | 0.0000 | +6.5528 |
|  | cs | 0.7438 | 0.0000 | −74.38 [−79.38, −69.38] | 0.0000 | +6.8672 |
| Gemma-3-4B (MK) | en | 0.9225 | 0.8950 | −2.75 [−5.25, −0.50] | 0.9702 | +0.3178 |
|  | pl | 0.8050 | 0.7775 | −2.75 [−5.75, +0.25] | 0.9658 | +0.1634 |
|  | uk | 0.7350 | 0.7250 | −1.00 [−4.50, +2.50] | 0.9864 | +0.0500 |
|  | cs | 0.8100 | 0.8000 | −1.00 [−3.75, +1.75] | 0.9877 | +0.0624 |

Retained fraction averaged over languages: Llama 0.9666, Qwen2.5-7B 0.0000
(on floor, not informative about languages), Gemma-3-4B 0.9775.
Full machine-readable output: `recount_needle.json`.

## Сторона core `results/2026-12-22_support/needle/needle.json @f523d22c` (після власних чисел)

Усі величини `official` збігаються до машинної точності (0 розбіжностей):
`delta` −0.285625 [−0.298229, −0.272914]; `gamma` −0.0147222 [−0.0391667,
+0.0098611]; `gamma_logit` −0.26186566 [−0.47897742, −0.07009728];
`gamma_share` +0.01035733 [−0.01069824, +0.03129205]; `by_language`, `by_model`
(усі три моделі), `cells`; вердикти `L3_rule="confirmed"`,
`L4_rule="depends on the scale"` / `L4="depends on the scale"`. Core також має
ознаки про підлогу Qwen2.5-7B; у нашому перерахунку вона збережена 0 %, а
середнє Llama+Gemma (опис, без Qwen) Δ = −2.19 [−3.56, −0.81] в. п.,
Γ points = +0.92 [−1.73, +3.65], logits = −0.038 [−0.282, +0.197],
fraction = +0.0155 [−0.0160, +0.0469].
