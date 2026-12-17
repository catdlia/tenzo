# kv_ptq: head-dim parametrization and the T51 V-bits family (coordinator, 2026-12-02)

Code change, prepared for H4 (SmolLM2, head_dim 64) and H3 (T51). Nothing was run on a real model.

## Changes

`tools/reference/kv_ptq.py`:
- `hadamard(seed=0, d=D)` caches per `(d, seed)`. `rotated()` and the KIVI rotation take `d` from `x.shape[-1]`.
- `bits(..., d=D)` and `_bits_fn(..., d)` use 16/d bits for per-token scales (INT8, per-token ternary).
- New schemes, all with K as in S3 (Hadamard + ternary g32):
  - `S3V2` — V 2-bit asym g32 + Hadamard;
  - `S3V3` — V 3-bit;
  - `S3V4` — V INT4.

`scripts/kv_eval_lib.py`:
- `coverage_stats_char_c(..., head_dim=128)` uses INT8 bits = 8 + 16/head_dim (only matters for head_dim ≠ 128).

## Checks

`tools/reference/test_kv_ptq_head_dim.py` compares against `kv_ptq.py@6a1ef22`. Run in the coordinator's container (torch 2.6.0) with `--old`; the agent runs it with `git show`. Result: **PASS**.
- **D = 128.** All 30 schemes and windowed variants give byte-identical K, V, alternative K and V, and masks for T ∈ {7, 64, 100}, and identical `bits()` at 5 contexts. The Hadamard matrix is identical.
- **D = 64.** The Hadamard matrix is orthonormal, the rotation is undone exactly, every scheme runs and gives finite outputs, and INT8 costs 8.25 bits.
- **Bits:**

  | Scheme | asymptotic | @512 | @1024 |
  |---|---|---|---|
  | S3 | 2.500 | 2.500 | 2.500 |
  | S3V2+s4r32 | 2.750 | 3.128 | 2.939 |
  | S3V3+s4r32 | 3.250 | 3.593 | 3.421 |
  | S3V4+s4r32 | 3.750 | 4.058 | 3.904 |
  | S13+s4r32 | 3.750 | 4.058 | 3.904 |

  S3V4 and S13 cost exactly the same bits: S3V4 has a ternary K and an INT4 V, S13 the reverse. Running both is a controlled test of where the extra bits help.
- **HF Llama path with head_dim 64.** `kv_eval_lib.EuroLLMRunner` on a random tiny `LlamaForCausalLM` (4 heads × 64, 2 layers) ran fp, `tenzo_int8`, `S3+s4r32`, `S3V4+s4r32` and `S3V2+s4r32`. Batched scoring equals B=1 HF eager exactly (max |Δlp| = 0) for every scheme. Container transformers 5.25.0; the laptop has 5.14.

## Still required from the agent (unchanged)

- The end-to-end regression: golden BitNet S3+s4r32 on 4 FLORES-32 windows must give byte-identical score files before and after this change.
- Run this test on the laptop: `python3 tools/reference/test_kv_ptq_head_dim.py`.
- `cmake-build-debug/coord_tmp/kv_ptq_old.py` is a scratch copy the coordinator could not delete. It is gitignored and can be removed.
