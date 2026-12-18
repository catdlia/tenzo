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
- `fp32` (default on CUDA): everything fp32. TF32 is switched off.

## Tests

```bash
python python/tests/test_schemes_match_kv_ptq.py   # byte equality with tools/reference/kv_ptq.py
python python/tests/test_hf_runner_tiny.py         # tiny random Llama/Qwen2/OLMo2/Mistral/Gemma2: parity, causality
```
