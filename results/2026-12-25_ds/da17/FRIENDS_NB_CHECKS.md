# D-A17 friends notebook: CPU checks

Code commit for notebook checkout: `ac96cf3eaafa2531572ef9cb58c7feb10478e376`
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
the bf16/bf16_kv32 guard is not called; all 7 legacy32 gates remain. A completed cell (`outputs.jsonl`
+ `meta.json`) is skipped only if `gpu_name`, `package_id`/`code_commit` (when passed), `regime`,
`sentence_set_sha256`, `n_sentences` and `outputs_sha256` match; any mismatch raises `RuntimeError`
instead of silent skip/overwrite.

Selftest: **126/126 PASS** in both transformers 4.57.6 (`selftest_checkpoint_tf457.txt`) and 5.14.1
(`selftest_checkpoint_tf514.txt`), including:
- `checkpoint_timeout_partial_saved`: exit code constant 42 and partial file present;
- `checkpoint_corrupt_partial_rejected`: wrong sentence hash, wrong regime, wrong index prefix and
  wrong package_id rejected;
- `checkpoint_resume_exact_legacy32`: continuous vs interrupted+resumed tiny legacy32 outputs identical
  byte-for-byte (ids, hyp, `outputs.jsonl`), meta `outputs_sha256` matches, resumed cell has `checkpoint_restarts >= 1`;
- `completed_cell_mismatch_rejected`: wrong `gpu_name`, wrong `package_id`, changed `outputs.jsonl`
  all raise `RuntimeError` from the completed-cell guard.

## PLAN §27 sync in notebook

- `PAIR_CONFIG` exact order 7B → 9B → 4B → Llama-2 with §27 estimates:
  7B 6.2 h / 19+40=59 units, 9B 8.0 h / 25+52=77, 4B 4.0 h / 12+26=38, Llama-2 7.8 h / 25+50=75;
  cumulative 59/136/174/249, 250-unit total cap.
- Cell 1 exposes `SPENT_BEFORE_UNITS`, `PAIR_UNIT_LIMIT`, `COLAB_BALANCE_BEFORE`; cell 2 refuses to start if
  `spent + estimate > 250`; watchdog = `min(1.25 × estimate, 250 − spent)` units; exceeding it marks the
  pair `stopped_watchdog` (whole pair «не виміряно», partial cells not for verdict). Instruction says
  `SPENT_BEFORE_UNITS` is sent by the owner and `PAIR_UNIT_LIMIT` must not be changed.
- Session accounting (23:10 §27 + agy 47): cell 1 starts `SESSION_START_MONOTONIC = time.monotonic()`,
  `SESSION_ID = uuid.uuid4().hex[:12]`, `SESSION_STARTED_UTC`; `watchdog_state.json` has a `sessions`
  list with `{id, started_utc, elapsed_s, balance_before, balance_after}` entries. The current session
  entry is updated to `time.monotonic() - SESSION_START_MONOTONIC`; rerunning cell 4 in the same session
  finds the same id (no double count); a new session appends a new entry. Totals are
  `elapsed_seconds = sum(elapsed_s)`, `estimated_units = elapsed/3600*9.59`.
- Cell 1 has `COLAB_BALANCE_BEFORE = None`, cell 5 has `COLAB_BALANCE_AFTER = None`; manifest and
  state record `colab_balance_before`, `colab_balance_after`, `colab_balance_diff` (`before - after`
  when both set), `accounted_units` and `accounting`. If `COLAB_BALANCE_AFTER` is still `None`, cell 5
  prints a Ukrainian reminder to fill it and rerun cell 5 before sending the zip (does not fail Run all).
- Cell 4 `_load_state()` fails fast (Ukrainian RuntimeError) if existing `watchdog_state.json` differs
  in `gpu_name`, `package_id` or `TENZO_COMMIT` from the current session; status `stopped_watchdog`
  (and other terminal statuses) returns immediately without spending more units.
- `USE_GOOGLE_DRIVE = True` default; without Drive (and not smoke) cell 2 stops with explanation that a
  session loss would wipe state and watchdog. State and completed cells live on Drive via `OUT_ROOT`.
- No token at all: no Secrets/userdata/`os.environ` token, all 12 repos `gated=False`, HF 429 stops
  cleanly and asks to wait 10–15 min and rerun cell 4 (progress on Drive, no token request).
- Regime only `legacy32`; no bf16/bf16_kv32 anywhere in notebook; validator enforces it.
- Probe completion checks `chrf_fp` of probe `fp` cells BEFORE calling `bits_da17.py power`; if any
  probe language has `chrF_fp < 20`, cell 4 sets `status=stopped_low_chrf`, stores `probe_chrf_fp` and
  `low_chrf_langs` in state, prints a Ukrainian message and lets cell 5 package the probe zip.
- Cell 5 manifest includes pair/status, commit, GPU, regime, package_id, FLORES sha256, elapsed seconds,
  estimated units, sessions list, accounting, COLAB balances/diff, watchdog limit and SHA-256 of every
  file; zip contains translations, meta, gates, logs and manifest. Secret patterns (`hf_`, `ghp_`,
  `github_pat_`, `AIza`, `sk-`) are checked on all files; email regex only on metadata/config/logs
  (`manifest.json`, `run_env.json`, `watchdog_state.json`, `power_*.json`, `logs/*`, `meta.json`),
  not on generated `outputs.jsonl`.

## Notebook validator and smoke (CPU)

`python3 scripts/build_da17_friends_nb.py validate` -> `validation OK`; rebuilding gives identical
notebook/guide SHA-256 (deterministic build).

Local CPU smoke (`SMOKE_MODE=True`, tiny random Llama hidden64/head_dim32 + Qwen tokenizer + real FLORES-200
tar SHA-256 `b8b0b767...11f6`), output in `friends_nb_smoke_tf457.txt`:
- no `HF_TOKEN`/`userdata.get`/`Colab Secrets` mentions in notebook code/markdown;
- Drive required: `USE_GOOGLE_DRIVE=False` with `SMOKE_MODE=False` → `RuntimeError` explaining Drive needed;
- CPU block at `SMOKE_MODE=False`: `RuntimeError: Потрібен GPU A100: CUDA недоступна...` before downloads;
- 250-unit cap: `SPENT_BEFORE_UNITS=240` + 7B estimate 59 → `RuntimeError: Пара 7b не стартує...`;
- cell4 first call under tiny `--max-seconds` → CLI exit 42, `paused`, `sessions=[1 entry]`;
- fail-fast state: mutated `gpu_name`/`package_id`/`TENZO_COMMIT` in `watchdog_state.json` all raise
  RuntimeError mismatch before any model;
- same-session cell4 rerun stays one session entry and `elapsed_seconds == elapsed_s` (no double count);
- simulated second session (`SESSION_ID=smoke-session-2`) resumes and completes: `sessions` has two
  entries, total equals sum of entries (90.1 s wall, units~0.2);
- HF 429 detector unit check passes (`_is_hf_429` on fake `HTTP 429 Too Many Requests` log);
- cell5 (with `COLAB_BALANCE_BEFORE=120`, `COLAB_BALANCE_AFTER=100`) → single
  `da17_7b_completed_<UTC>.zip`, `LEAK_AUDIT: PASS`; manifest SHA-256 and zip SHA-256 verified; 42 files;
  manifest has `colab_balance_before/after`, `colab_balance_diff=20.0`, `accounted_units=20.0`,
  `accounting=colab_balance_diff`, `sessions_count=2`, `regime=legacy32`, `package_id`, `code_commit`;
  `watchdog_state.json` in zip has balances and session entries with all keys; `run_env.json` has no
  env dump/usernames/email; every cell meta has regime legacy32, package_id, code_commit, outputs_sha256;
- `stopped_low_chrf` branch: `DA17_SMOKE_LOW_CHRF=1` → probe stops before power, no `power_7b.json`,
  state has `probe_chrf_fp={'deu':0.0,'pol':0.0}` and `low_chrf_langs`; cell 5 prints the reminder for
  missing `COLAB_BALANCE_AFTER=None`, still creates `da17_7b_stopped_low_chrf_<UTC>.zip` with
  `LEAK_AUDIT: PASS`; an email-like string appended to generated `outputs.jsonl` does not block packaging.

`SMOKE_MODE=False` is the committed default. Kaggle CPU smoke is left for agy after review.
