# Bits of the KV cache per layer: `tenzo.kv.plan`

The tool measures how much every layer suffers from compressing its keys (K) and its values (V), then splits a memory budget between them.
It is a research tool: the plan is chosen by an exact algorithm, but from an approximation (single layers added up), so look at the measured KL before you use it.

## Try it without a model

Sensitivities of Qwen3-1.7B are in the repository. From its root:

```
pip install -e .
python -m tenzo.kv.plan --langs uk,pl --budget 5 --sens results/2026-12-22_fix/data/qwen3-1.7b --out plan_dir
```

It prints the levels of K and V for every layer and writes `plan_dir/plan.json`. The KL in this mode is a prediction, not a measurement.

## Your own model and texts

```
python -m tenzo.kv.plan --model Qwen/Qwen3-1.7B-Base --langs uk,pl --budget 5 --text uk=uk.txt --text pl=pl.txt --device cuda --out plan_dir
```

- Every text gives 32 windows of 512 tokens, about 16 thousand tokens: 16 to measure, the next 16 to check. `--windows` and `--length` change that.
- The report then has the measured KL of the plan and of the uniform cache on the 16 windows the plan has not seen. If the plan is not better, the tool says so.
- The tool also prints how much less KL the added-up layers promise. In the first four models at 5 bits this put the models in the right order: a large promise
  meant a large gain, and where it was 6 % (EuroLLM-1.7B, English) the plan gave nothing. Below 10 % it warns you; that limit was set after seeing these models.
- One plan is made for all languages of `--langs`.
- Measuring needs a checkout of the repository (it runs `scripts/kv_alloc_measure.py`). A GPU is advised.

## Budget

Bits per cache element, with the scale and the minimum of every group of 32 included.

| Target | Types | Bits |
|---|---|---|
| `sim` (default) | 2, 4, 8, 16, 32, 64, 256 levels | 2, 3, 4, 5, 6, 7, 9 |
| `llamacpp` | q4_0, q5_0, q8_0 | 4.5, 5.5, 8.5 |

- Below 5 bits do not trust the prediction. In our check adding up single layers failed at 3 bits in all four models tested so far, and at 4 bits in two of them.
- llama.cpp has no cache type below 4.5 bits, so `--target llamacpp --budget 4` is refused.

## llama.cpp

`--target llamacpp` writes `llama.plan`, one line per layer: `<layer> <type of K> <type of V>`, and prints the command. Stock llama.cpp cannot read it. Apply
`results/2026-12-22_fix/engine/kv_plan.patch` to commit 7b923e6 and build. On EuroLLM-1.7B (four windows, CPU) the patched build without a plan gave the same
numbers as the stock one, and a mixed plan took the promised 18.50 MiB.

## What is known so far

Interim results are in `results/2026-12-22_fix/first/FIRST.md`. The gain depends strongly on the model.
