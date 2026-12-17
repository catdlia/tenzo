# H2: which response measures what? Normalization of R, fragility and a fourth response `excess` (coordinator, 2026-12-02)

Status: **exploratory**. `excess` was added after the 10-language results of `agent2/2026-11-26` (`results/2026-11-26_agent2/H2/`) had been seen. No model was run; same score files and same bootstrap (10,000, seed 0, paired by window).

- Script: `scripts/analyze_fertility_vs_competence.py --set flores11 --response excess`. The three pre-registered responses are unchanged: rerunning them reproduces the committed CSVs byte for byte.
- Outputs here: `regression_flores11_S3_s4r32_excess.csv`, `languages_flores11_S3_s4r32_excess.csv`, `meta_flores11_S3_s4r32_excess.json`.

## Why the responses disagree

On parallel windows, let:
- N_L — the number of tokens in language L, with N_L = φ_L · N_EN;
- B_L — the base nats, with B_L = κ_L · B_EN;
- ΣΔ_L — the extra nats from the KV scheme.

Then:
- **R_L** = ΣΔ_L / B_L − ΣΔ_EN / B_EN. Rewritten with `excess`, R_L = (N_EN / B_EN) · excess_L / κ_L + rel_EN · (1/κ_L − 1). So R divides the extra nats by κ. If a weaker model knowledge of L raises the damage in proportion to κ, R cancels exactly that part, and R is biased against finding a competence effect.
- **fragility / N_EN** = φ_L · Σ_bins (m_L − m_EN)(s_L + s_EN)/2. Here m is the mean damage in a base-NLL bin and s is the bin share (see `analyze_disparity_decomposition.py`). The explicit φ_L factor puts part of the φ coefficient into this response mechanically.
- **ratio_lt4** = damage per token at matched difficulty (b < 4), L over EN. It has neither N nor B in it, so it is the cleanest measure of per-token fragility.
- **excess_L** = (ΣΔ_L − ΣΔ_EN) / N_EN = φ_L · d̄_L − d̄_EN: the extra nats on L for the same content, per EN token. φ enters through the number of damaged tokens, and competence through the damage per token. This is the quantity a user of the cache pays for.

## Results (FLORES, 48 windows, 9 non-EN languages, S3+s4r32)

| Model | Response | β log φ [95% CI] | β log κ [95% CI] | Verdict |
|---|---|---|---|---|
| BitNet (VIF 1.5) | R (pre-reg.) | +0.67 [+0.32, +0.93] | +0.32 [−0.06, +0.62] | tokenization |
| | ratio_lt4 (pre-reg.) | −0.11 [−0.27, +0.07] | +0.98 [+0.85, +1.06] | competence |
| | fragility (pre-reg.) | +0.21 [+0.05, +0.38] | +0.83 [+0.69, +0.93] | both |
| | **excess (exploratory)** | **+0.44 [+0.22, +0.64]** | **+0.63 [+0.44, +0.79]** | **both** |
| EuroLLM (VIF 2.4) | R | +0.33 [−0.09, +0.75] | +0.21 [−0.21, +0.56] | collinear |
| | ratio_lt4 | +0.26 [−0.29, +0.80] | +0.36 [−0.18, +0.74] | collinear |
| | fragility | −0.28 [−0.68, +0.22] | +0.75 [+0.38, +0.97] | competence |
| | **excess (exploratory)** | +0.31 [−0.08, +0.68] | +0.38 [+0.03, +0.67] | competence (weak) |

Coefficients are standardized.

**Natural contrast in BitNet:** three languages with nearly the same fertility.

| Language | φ | κ | ratio_lt4 | excess (nats / EN token) |
|---|---|---|---|---|
| fr | 1.59 | 1.64 | 4.49 | +0.066 |
| es | 1.54 | 1.79 | 4.90 | +0.069 |
| cs | 1.50 | 2.79 | 8.88 | +0.111 |

At equal fertility, the language the model knows worse (higher κ) is damaged about twice as much per token. In BitNet every non-EN language, even the well-resourced fr and es, has a matched-difficulty ratio ≥ 4.5; in EuroLLM the ratio is 1.2–1.7.

## Wording for the paper

- **Allowed:** "In absolute extra nats for the same content both factors act: fertility multiplies the number of damaged tokens, and the model's competence in the language sets the damage per token. The relative-loss metric R divides by the base nats, which grow with κ, and therefore understates the competence effect."
- **Not allowed:** "R is driven by tokenization" as a causal statement, or any single-cause claim.
- **Caveats:**
  - 9 languages per model, all European;
  - EuroLLM's κ range is narrow (1.08–1.32), so its factors barely separate;
  - `excess` is exploratory.
