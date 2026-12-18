# Plan: `tenzo.kv` (2026-12-18)

Sections K2 and K3 are committed before any run. Later sections (K5) are appended and committed before the runs they govern.

## Plan (K2: regression)

**Reference code:** `tools/reference/kv_ptq.py`, `scripts/kv_eval_lib.py`, `scripts/run_h3_flores.py` at `0ae487c`. None of them is edited.

**Compute regimes.** The old HF runners are not "fp32 compute". Weights are bf16, each `Linear` runs in fp32 and its output is cast **back to bf16**, so hidden states, RMSNorm, RoPE, Q/K/V and the attention matmuls are bf16. Only softmax and log-softmax are fp32. The package names two regimes:

- `legacy`: the behaviour above. Default on CPU and the only regime compared with committed score files.
- `fp32`: weights and every activation in fp32. Used for GPU (T4 has no bf16) and for GPU↔CPU parity.

**Checks and pass rules.** Threads as in the old runs: 4 for BitNet, 6 for HF models.

| # | Check | Pass rule |
|---|---|---|
| R1 | `tools/reference/test_kv_ptq_head_dim.py` | `RESULT: PASS` |
| R2 | `tenzo.kv.schemes` against `kv_ptq@0ae487c`: all schemes and windowed variants, head dim 64 and 128, T in {7, 64, 100}, seeded random K/V, CPU fp32 | `torch.equal` on every output tensor, same dtype; identical `bits()` |
| R3 | Golden BitNet through `tenzo.kv`, `S3+s4r32`, FLORES-32 windows 0–3, EN and UK | header, `w` and `lp` lines byte-identical to the first 9 lines of `results/2026-11-24_agent2/H3/scores/bitnet/S3_s4r32_{en,uk}.txt` |
| R4 | EuroLLM-1.7B through `HFRunner` (`legacy`, CPU), windows 0–3, EN and UK, `fp`, `tenzo_int8`, `S3+s4r32`, against `results/2026-11-24_agent2/H3/scores/eurollm/` | token counts equal, and either `w`/`lp` lines byte-identical, or every window has \|ΔNLL\| ≤ 1e-4 nat and the 4-window pooled NLL ratio new/old is in [0.99999, 1.00001] |
| R5 | B=1 full forward against layer-major scoring in `HFRunner`, `fp` and `S3+s4r32`, windows EN 0 and UK 0 | max \|Δlp\| < 1e-5 |

**Control for R4.** The old `run_h3_flores.py` HF path is run on the same 4 windows in the current environment (copy of the script in a scratch tree, so no committed score file can be overwritten). If the old code does not reproduce the committed bytes here, byte identity is unreachable for environmental reasons and R4 is judged by the tolerance rule. If it does reproduce them, a non-identical `HFRunner` result is treated as a difference in my code and examined before the tolerance rule is applied.

**Stop rule.** If any of R1–R5 fails, no new experiment is run and the report states why.

**Amendment to K2, committed after the control run and before any run of `HFRunner` on a real model.**

- The committed HF score files were produced by the system Python (torch 2.11.0+cpu, transformers 4.57.6), not by `.venv` (torch 2.13.0, transformers 5.14.1). The old `run_h3_flores.py` does not start under `.venv`: `create_causal_mask` renamed `input_embeds` to `inputs_embeds`.
- In the system environment the old code reproduces the committed EuroLLM windows 0–3 byte for byte (all six files).
- R4 and R5 are therefore run twice, in both environments, with the pass rules unchanged. In the system environment (package on `PYTHONPATH`, nothing installed) a non-identical result counts as a difference in my code and is examined first. The `.venv` run is the check of the installed package.

## Plan (K3: GPU↔CPU parity smoke)

- Model `Qwen/Qwen2.5-0.5B`, FLORES-32 windows 0–3, EN and UK, schemes `fp` and `S3+s4r32`.
- Regime `fp32` on both sides: laptop CPU against Kaggle T4 (one GPU). TF32 and autocast off.
- **Baseline rule (`fp`):** every window \|ΔNLL_GPU − ΔNLL_CPU\|, that is \|NLL_GPU − NLL_CPU\|, ≤ 1e-3 nat.
- **Quantized rule (`S3+s4r32`):** every window \|NLL_GPU − NLL_CPU\| ≤ 0.05 nat, and for each language the pooled rel (ΣΔ/ΣB over the 4 windows) differs by ≤ 0.02 percentage points. The wider bound is because ternary thresholds and rounding can flip on 1-ulp differences between devices.
- **Outcomes, fixed now:**
  - Both pass: GPU runs may proceed. GPU numbers are reported as matching CPU only within the measured differences.
  - Baseline passes, quantized fails: H5 and H4b may still run, because every arm of each comparison runs on the same device type and regime. The report states that GPU quantized numbers are not interchangeable with CPU ones, with the measured differences.
  - Baseline fails: stop. No H5/H4b/H6 runs until the cause is found.
