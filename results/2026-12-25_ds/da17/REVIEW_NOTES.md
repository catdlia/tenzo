# D-A17: gate diagnosis and bf16 mode (25-26.12)

## 1. Gate prefill KL on gemma-2-9b-it (+13 %)

The gate compared two different things: bits_measure's `Meter.window(seq, ["fp", "u16"])` runs a **batch of two**
rows (fp and u16) with `MainHook`, while our `GEN.prefill_logits(...)` runs **B=1** with
`QuantizedKVCache(UQuantizer)`. The u<L> grid is discontinuous per token/group: `lo`/`hi` from amin/amax and
`round((y-lo)/s)`. On CPU (transformers 4.57.6 and 5.14.1) the two paths coincide to 0.0 on tiny Gemma-2 with the
real settings; on the L4 the B=2 vs B=1 GEMM differs by a few ulp of fp32, and a rounding boundary flip changes a
quantized K/V value by one grid step. The number of K/V values in 9B (42 layers × 8 KV heads × 64 tokens × 256
dims × 2) amplifies that to +13 % mean KL and 7.9e-3 max diff.

Fix: the reference is now **B=1** full forward with `MainHook([scheme])` (façade for a one-row meter), and our cache
is B=1; fp prefill parity is checked separately. `gate_prefill_kl` records `reference_batch=1`; the selftest spies
on every `inner` call and asserts `max(batch) == 1`. A tiny Gemma-2 now uses the real settings:
`query_pre_attn_scalar=32` (for head_dim 32), `attn_logit_softcapping=50`, `final_logit_softcapping=30`,
`sliding_window=16`, alternating `layer_types`. The same test passes under transformers 4.57.6 and 5.14.1.

## 2. bf16 regime (agy 7ed35b91)

- `HFRunner(dtype="bf16")`: all parameters and activations bf16 (asserted), no `_upcast_non_linear`, no fp32
  Linear casts; `disable_tf32()` stays; `runner.logits`, log-softmax and KL are fp32/fp64; `UQuantizer`/`MainHook`
  compute in fp32 and return bf16.
- `enter_legacy32`/`exit_legacy32`: temporary reversible switch of the same bf16 runner to the legacy32
  computation for the descriptive guard; parameters are restored to bf16 and asserted.
- New gates recorded in every cell `meta.json`:
  - `fp_prefill`: B=1 fp prefill token log-prob parity < 1e-5;
  - `prefill_kl_u16/u8`: B=1 cache KL against B=1 MainHook reference < 1e-5;
  - `regime_check`: descriptive `mean_kl_bf16`, `mean_kl_legacy32` and ratio on 64 tokens for u16 and u8;
    guard `0.75 <= ratio <= 1.35`; with `ok=false` the run stops before leaving a cell;
  - `fp_parity`, `batch_repro`, `no_double_quant` unchanged, now also exercised in bf16 for all four families.
- `generate_cells` writes `regime` into meta; `analyze_main` and `check_probe_gates` require the same regime in
  every cell of a pair and require `regime_check` when the regime is bf16.
- `generate_batch` and `decode_step` now compute runner.logits only for the last hidden position
  (`last_hidden_state[:, -1:, :]`), not for all prompt positions; prefill gates still use all positions.
- `run --regime` accepts `bf16` (new default), `legacy32`, `fp32`.

## 3. CPU speed probe

Tiny Llama (hidden 64, 2 layers, batch 1, 20 decode steps after a 64-token prefill), CPU threads 2:

| model | bf16 | legacy32 |
|---|---|---|
| tiny Llama | 2.32 ms | 2.22 ms |
| tiny Gemma-2 | 3.83 ms | 3.83 ms |

(on a 64-wide tiny model both are dominated by Python/overhead; see `bf16_bench.txt`)

CPU bf16 is emulated and not representative. L4 forecast: decoding streams bf16 weights once per step instead of
casting every Linear weight to fp32 every step. 7B bf16 (~14.5 GB) at L4 ~300 GB/s memory bandwidth is at least
~0.048 s/step for batch 12 (vs 0.43 s/step measured in legacy32), plus attention/overhead: forecast **0.06–0.09
s/step** (5–7× faster). 4B ~0.04–0.06 s/step, Llama-2-7B ~0.06–0.09 s/step. Prefill also drops the per-call
weight cast; total D-A17 forecast should fall well inside the 35-unit limit.

A100 forecast: HBM ~1.5–2 TB/s and bf16 tensor cores. 7B weights ~14.5 GB stream in ~0.01 s, plus attention/KV
and Python overhead: **~0.015–0.025 s/step** for 7B/Llama-2 and ~0.010–0.020 s/step for 4B; prefill also much
faster than legacy32. At ~9.59 units/hour on Colab A100, even 2× conservative 0.03 s/step keeps D-A17 well
below 35 units; the dominant remaining cost is prompt prefill and model loading, not decode.

## Selftest

`python3 scripts/bits_da17.py selftest`: PASS 80/80 (transformers 4.57.6); the same on 5.14.1 also PASS 80/80.
