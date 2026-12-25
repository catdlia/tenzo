# D-A17 code notes for core/agy review

Files:
- `python/tenzo/kv/generate.py` — `UQuantizer` (the same u<L> grid as `bits_measure.py::MainHook._u`),
  `QuantizedKVCache(DynamicCache)` (quantizes only new K/V tokens once; stores already-quantized/dequantized
  tensors), `prefill_logits`, `generate_batch` (greedy, left-padded batches, stop on EOS/newline/limit).
- `python/tenzo/kv/runners.py` — added `HFRunner.logits(h)`: the same fp32 chunked LM head as `bits_measure.py::Meter.logits`
  (softcap and logits_scaling included), needed because `legacy32` has no usable bf16 `lm_head` for `model.generate`.
- `scripts/bits_da17.py` — CLI `selftest`, `run`, `power`, `verdict`; implements FLORES-200 loading, 5-shot prompt,
  gates, chrF++ statistics, paired sentence bootstrap, power simulation and the verdict rule.

Mapping to PLAN.md §21 and amendments (25.12 02:42, 03:08):
- Pairs §21+§23: 9B (`mamaylm-9b`, `bggpt-9b`; UK/BG), 7B (`bielik-7b`, `leolm-7b`; PL/DE), 4B
  (`mamaylm-4b`, `bggpt-4b`; UK/BG), Llama-2 (`qra-7b`, `leolm-llama2-7b`; PL/DE); each pair has its own
  probe model (`gemma-2-9b-it`, `mistral-7b`, `gemma-3-4b-it`, `llama-2-7b`) on its two languages (`dev`);
  `summary` builds the §23 table and the sentence 'repeated on the task in k of pairs with power'.
- FLORES-200 devtest (1012) for verdict, dev (997) for probe; first 5 dev sentences are the fixed prompt examples
  and are excluded from the probe (992). Prompt text is identical for all four models: 5 `English: ...\n<Target>: ...`
  examples followed by the target-language prefix; raw completion (no chat template), so base Bielik/LeoLM and instruct
  9B get the same prompt. Greedy decoding, max_new_tokens 256 (amendment), stop on EOS or newline, sentence hashes stored.
- Schemes: fp, u16 (L=16, 4 bits), u8 (L=8, 3 bits), the exact `u<L>` grid of bits_measure.py; entire cache including prompt
  compressed. `rot_seed = 0` (Hadamard seed 0 in `schemes.hadamard_like`).
- Gates before numbers: prefill KL against `bits_measure.py` for u16/u8 (<1e-5; selftest max 3.3e-10, corrupted reference
  fails at 3.3e-4); no-double-quantization test; fp generation token-identical to `model.generate` in fp32 and legacy32;
  batched left-padded generation (4 prompts with different lengths) equals individual generation for fp and u8, and two
  identical runs are byte-identical; single-card gate in `verdict`: all cells of a pair must carry same GPU name, torch
  and transformers versions (written in each cell meta as `runner_info`); chrF_fp >= 20 per cell; truncated <2 %, empty
  <1 %, refusal/wrong script <1 % for instruct 9B and 4B; sentence/ref hash checks. The harm gate is checked only before
  'not repeated', not before 'repeated'.
- `power` (after core review 16:36): probe must contain fp, u16, u8; power is computed for both u16 and u8. In each
  outer draw of 1012 sentences from the 992 dev sentences, sibling = compressed probe output, own = compressed probe
  output on a random half of sentences (Bernoulli 0.5 per sentence) and fp output on the rest; effect = sibling loss -
  own loss, corpus chrF++ recomputed from per-sentence sacrebleu statistics; an inner paired sentence bootstrap checks
  that both language lower bounds are > 0 (no normal approximation).
- `verdict`: effect = mean of the two taught-language contrasts, corpus chrF++ on resampled sentences; harm gate requires
  both sibling-language loss lower bounds > 0; repeated iff both language effect lower bounds > 0; not repeated iff the
  upper bound of (effect - 0.25 * mean sibling loss) < 0; otherwise undetermined. `chrF++` and `ΔchrF/chrF_fp` are stored.
