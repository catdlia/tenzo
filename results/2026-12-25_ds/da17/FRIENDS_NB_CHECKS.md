# D-A17 friends notebook: CPU checks

Code commit for notebook checkout: `b1eafaf1515ad492c3fd5944a38ff856d9e5f3ed` (`scripts/bits_da17.py`).
Notebook builder: `scripts/build_da17_friends_nb.py` (deterministic `build` / `validate`).
Notebook: `notebooks/da17_friends_legacy32.ipynb`; guide: `notebooks/DA17_FRIENDS_GUIDE_UK.md`.

## Checkpoint / watchdog in `scripts/bits_da17.py`

Added `--checkpoint-every` (default 0) and `--max-seconds`; `.partial.jsonl` has a header bound to
`model/scheme/lang/split/regime/sentence_set_sha256/n_sentences` and rows with prefix indices/prompt hashes;
resume validates the header, prefix indices and prompt hashes, continues at the chunk boundary, atomically
writes `outputs.jsonl` and `meta.json`, removes partial on completion; timeout exits with code 42.
`legacy32` remains clean: the bf16/bf16_kv32 regime guard is not called; all 7 legacy32 gates remain.

Selftest: **125/125 PASS** in both transformers 4.57.6 (`selftest_checkpoint_tf457.txt`) and 5.14.1
(`selftest_checkpoint_tf514.txt`), including:
- `checkpoint_timeout_partial_saved`: exit code constant 42 and partial file present;
- `checkpoint_corrupt_partial_rejected`: wrong sentence hash, wrong regime and wrong index prefix rejected;
- `checkpoint_resume_exact_legacy32`: continuous vs interrupted+resumed tiny legacy32 outputs identical
  byte-for-byte (ids, hyp, `outputs.jsonl`).

## Notebook validator and smoke (CPU)

`python3 scripts/build_da17_friends_nb.py validate` -> `validation OK`; rebuilding gives identical
notebook/guide SHA-256 (deterministic build).

Local CPU smoke with `SMOKE_MODE=True` on tiny random Llama + Qwen tokenizer + real FLORES-200 tar
(SHA-256 `b8b0b767...11f6`), output in `friends_nb_smoke_tf457.txt`:
- CPU block at `SMOKE_MODE=False`: `RuntimeError: Потрібен GPU A100: CUDA недоступна...` (before downloads);
- cell4 first call under tiny `--max-seconds` -> CLI exit 42, status `paused`, `watchdog_state.json` saved;
- cell4 second call -> resumed and `completed` (elapsed 29.8 s, ~0.1 units);
- cell5 -> single `da17_7b_completed_<UTC>.zip`, `LEAK_AUDIT: PASS`, manifest SHA-256 matches, all listed
  file hashes verified in the zip, `watchdog_state.json`/`run_env.json`/`manifest.json` present, 42 files.

`SMOKE_MODE=False` stays the default in the committed notebook. `PAIR_CONFIG` is marked
`# SYNC WITH core_38_friends PLAN`; current hours/units are provisional (6.5 h / 62.5 units per pair =
250 units across 4 pairs, rate 9.59 units/h) and will be replaced when core's table arrives. Kaggle CPU smoke
is left for agy after review.
