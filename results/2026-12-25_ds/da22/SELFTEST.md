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
