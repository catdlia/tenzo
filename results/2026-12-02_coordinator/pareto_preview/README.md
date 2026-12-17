# T51 preview: bits vs language disparity on FLORES-32 (BitNet), existing points only (coordinator, 2026-12-02)

Status: **exploratory preview**. No model was run. Only existing score files are used: H1 `results/2026-11-24-b_agent2/H1/scores` and H3 `results/2026-11-24_agent2/H3/scores/bitnet`. Both directories share byte-identical fp32 and S3+s4r32 files.

The V-bits family (S3V2/S3V3/S3V4) is defined in `kv_ptq` but not run yet. The script skips it until its score files exist.

- Scripts: `scripts/analyze_pareto_bits.py`, then `scripts/plot_pareto_bits.py`.
- Convention: R = rel_UK − rel_EN, pooled (ΣΔ/ΣB). Paired window bootstrap, 10,000 resamples, seed 0, 32 windows.
- Bits are effective bits per K/V element at 512 tokens. They use the `kv_ptq.bits` constants and the r_eff convention of H1's `char_window_coverage.csv`, so a character window spends different bits in EN and UK. The x-axis is the mean of the two.

| Policy | Family | bits (EN / UK) | R, pp [95% CI] | Pareto |
|---|---|---|---|---|
| S3 C80 | character window | 2.77 (2.71 / 2.83) | +1.00 [+0.50, +1.47] | yes |
| S3 r19 / r32 | token window scaled by fertility | 2.81 (2.74 / 2.88) | +0.93 [+0.44, +1.44] | yes |
| S3 r32 | token window (baseline) | 2.87 (2.87 / 2.88) | +1.22 [+0.83, +1.64] | |
| S3 C120 | character window | 2.88 (2.79 / 2.96) | +0.96 [+0.52, +1.39] | |
| S3 C160 | character window | 2.98 (2.87 / 3.08) | +0.74 [+0.42, +1.07] | yes |
| S3 r32 / r54 | token window scaled by fertility | 2.98 (2.87 / 3.09) | +0.71 [+0.35, +1.07] | yes |
| S3 C240 | character window | 3.16 (3.01 / 3.31) | **+0.35 [+0.11, +0.59]** | yes |
| S13 (K INT4, V ternary) | more bits in K | 4.04 | +1.23 [+1.00, +1.47] | |
| V-only C120 (K INT8) | more bits in K | 5.50 | +0.93 [+0.63, +1.25] | |
| INT8 | reference | 8.13 | −0.00 [−0.08, +0.07] | yes |

## What the preview shows

- **Bits in K buy nothing for disparity.**
  - S13 spends +1.17 bits per element over S3 r32 (K INT4 instead of ternary) and leaves R unchanged: +1.23 vs +1.22.
  - INT8 K on top of the C120 character window costs 2.6 more bits and leaves R the same: +0.93 vs +0.96.
- **Reallocating INT8 slots by language is the cheapest lever so far.**
  - Scaling the token window by fertility or defining it in characters lowers R at +0.1–0.3 bits.
  - C240 reaches R +0.35 at 3.16 bits, the lowest R within the 3.5-bit budget among existing points.
- **Open question for T51.** Do S3V2 (3.13 bits), S3V3 (3.59) and S3V4 (4.06, the same bits as S13) beat the window policies? S3V4 versus S13 is the clean test, because the two schemes spend exactly the same bits, once on V and once on K.

## For the agent

1. Run `S3V2+s4r32`, `S3V4+s4r32` and, if time allows, `S3V3+s4r32` on the FLORES-32 windows with `run_h3_flores.py`. Write the score files under `H3/scores/bitnet/` of the new session.
2. Then run:

   ```bash
   python3 scripts/make_vbits_coverage.py
   python3 scripts/analyze_pareto_bits.py --extra-coverage results/2026-12-02_coordinator/vbits_coverage.csv \
     --extra-scores results/<session>/H3/scores/bitnet --out results/<session>/H3
   python3 scripts/plot_pareto_bits.py --dir results/<session>/H3
   python3 scripts/analyze_iso_loss_bits.py --families token_r,char_C,v_bits \
     --extra-coverage results/2026-12-02_coordinator/vbits_coverage.csv \
     --extra-scores results/<session>/H3/scores/bitnet --out results/<session>/H3/iso_loss
   ```
