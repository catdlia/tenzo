# D-A22 self-tests (02.01, CPU only)

All commands were run on the laptop CPU; no GPU/Kaggle/Colab/Modal job was started.

- `python scripts/bits_da22_ids.py --selftest` — PASS (full-window ordering/count invariants).
  The builder also re-ran end to end in `scripts/bits_da22_ids.py` and asserted the first 32
  lines of every new file equal the committed 32-window ids byte for byte.
- `python scripts/bits_da22.py selftest` — PASS:
  synthetic verdict branches (`повторено`, `протилежне`, `не повторено`,
  `лише за рахунок найсильнішої пари`), document bootstrap, old-32 gate matching and
  KL/flip mismatch detection, and an actual `bits_measure.py` run on a tiny Llama CPU model
  with the new full ids layout and the four new columns.
- `python scripts/bits_da22_mmlu.py selftest` — PASS:
  synthetic A analysis branches, tiny-tokenizer context answer check, and the actual A runner
  on a tiny Llama CPU model with a synthetic 205-question dataset:
  probe (package gate on 200 questions for both languages and three schemes: max |Δ log p| ≈
  1e-7, same answers), check (200 fp rows), main (reuses 200 fp rows from check and computes 5;
  resume after keeping 50/205 u8 rows computes 155 and leaves 205), no question text written.
- `python scripts/bits_da22_mmlu.py check-tokens ...` — all 12 tokenizers: context answer tokens
  single and equal to the expected ids; results in `TOKENIZER_CHECK.json`.
- `python scripts/bits_selftest.py llama` — existing `bits_measure.py` checks still pass after
  the new columns were added.

## Second round after ds_core_73 / ds_core_74 (02.01 03:15)

- B gate now checks n, sum log p per window (≤ 1e-3) and cell KL (`|½·log2| ≤ 0.137` bits);
  selftest: 5 % KL rounding in one window passes, level shift u8-as-u16 fails, log-p mismatch
  fails, flip mismatch is printed without threshold.
- Combined new NTREX + WMT24++ pooled bootstrap tested (documents resampled separately, tokens
  summed, no verdict).
- A package gate on the tiny CPU model: fp same answers / max |Δ log p| ≈ 1.2e-7; u16/u8
  medians package-vs-single ≈ 3.2e-8 vs compressed-vs-fp 0.0052 / 0.0133; different answers
  printed; meta records batch_size=32 and card.
- A analysis tests: verdict branch ignores Mistral condition (number printed beside only),
  eligible list mandatory and <2 stops without a CoT-SFT verdict, 11180 assertion, batch_size
  and card mismatch inside a pair refuse the verdict, leave-one-pair-out and placebo warning
  keys present, probe report has D / net loss / k CI / second condition.

## Third round after ds_core_75 (02.01 03:30)

All five cases are tested on files through `run_verdict` / `analyze_a_verdict` / the actual runner:

- `run_verdict`: missing meta and different card inside a pair return six values and write
  `B_VERDICT.json` with the reason (no `ValueError`); combined new-window cell KL equals
  `sum(KL)/sum(n)` = 0.01 in the fixture (not half the sum of corpus sums).
- `analyze_a_verdict`: CoT-SFT missing meta or a different batch_size disables only the
  CoT-SFT row (main verdict remains); one missing cell of an eligible pair stops with the
  cell name (`leolm-7b|pol`) and no verdict.
- runner: an existing output directory with another batch_size or card refuses continuation;
  fp reused via `--reuse-fp` with another batch_size or card refuses.

## Fourth round: speed (02.01 06:15)

- Commit 1 (incremental append): `bits_da22_mmlu.py selftest` checks that truncating a cell mid-line
  and resuming produces the same JSONL file byte for byte as an uninterrupted run (no duplicates,
  unfinished last line discarded).
- Commit 2 (layer group): tiny llama, mistral (sliding window) and qwen3 CPU models (2 layers,
  12 questions of varying lengths, pol+deu, fp/u16/u8): layer gate on 6 questions/language has
  max |Δ log p| = 0.0, exact zero, same answers; outputs are byte-identical to the old
  `--layer-group 0 --batch-size 1` path; resuming after truncating a cell mid-line reproduces the
  same files; meta has `layer_group=4`, `layer_group_gate`, `commit`, `seconds_per_pass`.
  Mandatory layer gate rejects `--gate-questions 0` when `--layer-group > 0`.
