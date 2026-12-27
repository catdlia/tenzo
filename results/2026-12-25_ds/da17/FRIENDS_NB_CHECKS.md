# D-A17 friends notebook: CPU checks

Code commit for notebook checkout: `69bafce45277bd5c4f7cf3b88ed7a88be885d598`
(`scripts/bits_da17.py`). Notebook builder: `scripts/build_da17_friends_nb.py`
(deterministic `build` / `validate`). Notebook: `notebooks/da17_friends_legacy32.ipynb`;
guide: `notebooks/DA17_FRIENDS_GUIDE_UK.md`.

## Checkpoint / watchdog in `scripts/bits_da17.py`

Added `--checkpoint-every` (default 0), `--max-seconds`, `--package-id`, `--code-commit`.
`.partial.jsonl` has a header bound to model/scheme/lang/split/regime/sentence_set_sha256/n_sentences,
GPU name, package_id and code_commit, plus rows with prefix indices and prompt hashes. Resume validates
the header, prefix indices, prompt hashes, GPU and package/code; continues at the chunk boundary; records
`checkpoint_restarts` and `outputs_sha256` in meta; atomically writes `outputs.jsonl` and `meta.json`
(temp+replace), removes partial on completion; timeout exits with code 42. `legacy32` remains clean:
the bf16/bf16_kv32 guard is not called; all 7 legacy32 gates remain.

Selftest: **125/125 PASS** in both transformers 4.57.6 (`selftest_checkpoint_tf457.txt`) and 5.14.1
(`selftest_checkpoint_tf514.txt`), including:
- `checkpoint_timeout_partial_saved`: exit code constant 42 and partial file present;
- `checkpoint_corrupt_partial_rejected`: wrong sentence hash, wrong regime, wrong index prefix and
  wrong package_id rejected;
- `checkpoint_resume_exact_legacy32`: continuous vs interrupted+resumed tiny legacy32 outputs identical
  byte-for-byte (ids, hyp, `outputs.jsonl`), meta `outputs_sha256` matches, resumed cell has `checkpoint_restarts >= 1`.

## PLAN §27 sync in notebook

- `PAIR_CONFIG` exact order 7B → 9B → 4B → Llama-2 with §27 estimates:
  7B 6.2 h / 19+40=59 units, 9B 8.0 h / 25+52=77, 4B 4.0 h / 12+26=38, Llama-2 7.8 h / 25+50=75;
  cumulative 59/136/174/249, 250-unit total cap.
- Cell 1 exposes `SPENT_BEFORE_UNITS` and `PAIR_UNIT_LIMIT`; cell 2 refuses to start if
  `spent + estimate > 250`; watchdog = `min(1.25 × estimate, 250 − spent)` units; exceeding it marks the
  pair `stopped_watchdog` (whole pair «не виміряно», partial cells not for verdict).
- Regime only `legacy32`; no bf16/bf16_kv32 anywhere in notebook; validator enforces it.
- Probe stop (`chrF_fp < 20` or u8 power `< 0.8`) skips main. One card A100 check and all meta cells must
  have the same GPU/package/code/regime.
- Cell 5 manifest includes pair/status, commit, GPU, regime, package_id, FLORES sha256, elapsed seconds,
  estimated units, watchdog limit and SHA-256 of every file; zip contains translations, meta, gates,
  logs and manifest; leak audit blocks token patterns, HF_TOKEN and email.

## Notebook validator and smoke (CPU)

`python3 scripts/build_da17_friends_nb.py validate` -> `validation OK`; rebuilding gives identical
notebook/guide SHA-256 (deterministic build).

Local CPU smoke (`SMOKE_MODE=True`, tiny random Llama hidden64/head_dim32 + Qwen tokenizer + real FLORES-200
tar SHA-256 `b8b0b767...11f6`), output in `friends_nb_smoke_tf457.txt`:
- CPU block at `SMOKE_MODE=False`: `RuntimeError: Потрібен GPU A100: CUDA недоступна...` before downloads;
- 250-unit cap: `SPENT_BEFORE_UNITS=240` + 7B estimate 59 → `RuntimeError: Пара 7b не стартує...`;
- cell4 first call under tiny `--max-seconds` → CLI exit 42, `paused`, watchdog state saved;
- cell4 second call → resumed/completed (32.6 s, ~0.1 units);
- cell5 → single `da17_7b_completed_<UTC>.zip`, `LEAK_AUDIT: PASS`; manifest SHA-256 and zip SHA-256
  verified; 42 files; `run_env.json` has no env dump/usernames/email; every cell meta has regime legacy32,
  package_id, code_commit, outputs_sha256.

`SMOKE_MODE=False` is the committed default. Kaggle CPU smoke is left for agy after review.
