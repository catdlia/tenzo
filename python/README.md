# `tenzo.kv`

KV-cache fake-quantization simulator: how much does quantizing the K/V cache hurt a model, token by token. It works with Hugging Face causal LMs that use the attention interface, and with the golden BitNet reference.

## Install

```bash
pip install -e .            # from the repository root; torch, numpy, transformers
pip install -e ".[gpu]"     # adds accelerate, needed for --device-map
```

No MLIR, no C++ engine. `BitNetRunner` needs a repository checkout (it loads `tools/reference/golden_bitnet.py`).

## Score windows

```bash
python -m tenzo.kv.cli --model Qwen/Qwen2.5-0.5B --name qwen2.5-0.5b --device cuda --dtype fp32 \
    --ids en=flores_qwen_en.ids --ids uk=flores_qwen_uk.ids \
    --schemes fp,tenzo_int8,S3+s4r32 --out out/qwen0.5 --check
```

An ids file has one window per line, space-separated token ids, BOS first. Output: one `<scheme>_<lang>.txt` per pair (window NLL and per-token log-probabilities) and `meta.json`.

```python
from tenzo.kv import HFRunner, score_windows, schemes

runner = HFRunner("Qwen/Qwen2.5-0.5B", device="cuda", dtype="fp32")
score_windows(runner, {"en": "en.ids", "uk": "uk.ids"}, ["fp", "S3+s4r32"], "out", model_name="qwen")
schemes.bits("S3+s4r32", 1024, d=64)     # effective bits per K/V element
```

## Schemes

`fp` (no quantization), `tenzo_int8`, `S1`–`S4`, `S8`–`S14`, `S3V2`/`S3V3`/`S3V4`; suffix `+s<S>r<R>` keeps the first S and the last R tokens in INT8; `K8V:` / `KV8:` keep K or V in INT8; `S3+s4c<C>` is a window measured in characters (needs per-sequence masks, see `data.char_window_mask`). Definitions: `tenzo/kv/schemes.py`.

## Two compute regimes (not interchangeable)

- `legacy` (default on CPU): bf16 weights, linears computed in fp32 and cast back to bf16. Reproduces the committed CPU results.
- `fp32` (default on CUDA): weights and activations fp32, **log-softmax in fp64**. TF32 is switched off. (The fp64 log-softmax removes a CPU-GPU offset of about 5e-5 nat per token that comes from summing 150k fp32 exponentials.)

Even in `fp32`, the NLL of a ternary scheme such as `S3+s4r32` is numerically chaotic on some models (Qwen2.5-0.5B): a relative 1e-6 noise on the embeddings moves a window's NLL by tens of nats. Only pooled statistics are comparable across devices.

## Numerical replicate

`--perturb-eps 1e-6 [--perturb-seed 1]` multiplies the input embeddings by `1 + eps * N(0, 1)` after the checks. It is used to see whether a verdict survives numerical noise (`replicate/` directories of H5 and H4b).

## Tests

```bash
python python/tests/test_schemes_match_kv_ptq.py   # byte equality with tools/reference/kv_ptq.py
python python/tests/test_hf_runner_tiny.py         # tiny random Llama/Qwen2/OLMo2/Mistral/Gemma2: parity, causality
```

## Real engine: llama.cpp (`llamacpp` backend)

The same score files, but with the real KV cache types of llama.cpp instead of a fake quantization (the T53 experiment, `results/2026-12-19_realkv/`).
`LlamaCppRunner` drives `tools/llamacpp_score` (build and rules: `results/2026-12-19_realkv/PLAN.md`; the binary is looked up in `$LLAMACPP_SCORE`,
default `~/tenzo-refs/llamacpp-build-cpu/llamacpp_score`) on a GGUF file and the ids files of this package:

```bash
python -m tenzo.kv.cli --engine llamacpp --gguf model-q8_0.gguf --name m --wtype Q8_0 --threads 6 \
    --ids en=en.ids --ids uk=uk.ids --schemes fp,lcpp:q8_0:q8_0,lcpp:q4_0:q8_0,lcpp:q8_0:q4_0 --out out/m
```

Schemes: `fp` (= `lcpp:f16:f16`) and `lcpp:<K>:<V>` with `f16`, `q8_0`, `q5_1`, `q4_0` (`iq4_nl` on the CPU build). Flash attention is forced on (a quantized V needs it).
The ids are fed as given (no tokenization, no chat template); character-window masks are not supported. The numbers are teacher-forced NLL of the prefill path: see section 3
of `results/2026-12-19_realkv/REALKV_REPORT.md` for what that means for the CPU and CUDA kernels. Test: `python python/tests/test_llamacpp_runner_tiny.py` (skips without a build).
