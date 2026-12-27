# D-A16b probe recount (Qwen3-1.7B, UK-0 checkpoints 12.5M/25M/50M, FLORES)

Raw data: `claude/2026-12-19-colab` @ `5ed9e875`,
`results/2026-12-22_req/core_da16b/measure/probe/{base,12.5M,25M,50M}/windows.csv`.
Own code: `recount_da16b_probe.py` (no imports of `scripts/bits_da16.py`; own loader, cross-delta
interpolation on L=8..64, paired window bootstrap 10 000 seed 0, did and decision).
Gates checked: all `meta.json` eager < 1e-3, legacy32, `qwen_nobos`, rotation 0, identical GPU/software
(A100-SXM4-40GB, torch 2.14.1+cu130, transformers 5.14.1), tokens equal across base/checkpoints for all
8 FLORES languages, KL finite and falling with L, `loss_finite=true` for all three checkpoints,
`prepare.json`/`dedup_log.json` `final_overlap_zero=true` (and disjoint). All gates pass.

Formula: for each model/language `delta = b − 4` at L=16 on FLORES (largest crossing of log KL(L) over the
model's English L=16 KL/token target, clipped [−1,2]). For a checkpoint:
`ukr_drop = delta(base,ukr) − delta(cp,ukr)`;
`other_drop = mean_{deu,pol,ces,bul,tur,ell}(delta(base,l) − delta(cp,l))`;
`did = ukr_drop − other_drop`, 95 % CI by paired window bootstrap (10 000 draws, seed 0).

| Checkpoint | did [95 %] | nan |
|---|---:|---:|
| 12.5M | +0.0653 [+0.0385, +0.0934] | 0 |
| 25M | +0.0621 [+0.0351, +0.0908] | 0 |
| 50M | +0.0731 [+0.0466, +0.1009] | 0 |

Decision (PLAN §26, point estimate on 50M): did(50M) = +0.0731 < 0.10 → **стоп** (main runs of the second
base are not launched). The interval is entirely positive and its upper bound (+0.1009) is just above 0.10;
Point 12.5M/25M are diagnostics only.

## Prohibited-before-own check and comparison

`probe_verdict.json`, the core `da16b/` directory and the PLAN 27.12 20:55 entry were not opened before
computing our numbers. **However**, a `grep` used to locate PLAN §26 in `results/2026-12-22_support/PLAN.md`
accidentally printed lines 1452–1458 (the 27.12 20:55 entry) containing the three did point estimates; this is
disclosed to core. Own script was written and run from raw `windows.csv` independently; after obtaining our
numbers, we opened `probe_verdict.json @5ed9e875`: **0 differences** to machine precision for all three
checkpoints (point/lo/hi/nan) and decision `стоп`.
