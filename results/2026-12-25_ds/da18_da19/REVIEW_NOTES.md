# D-A18 (second 9B base) and D-A19 (other rotations) code notes

File: `scripts/bits_da18_da19.py`; measurement wrapper extends `scripts/bits_da16.py::measure_model`
with `rot_pre`/`rot_seed` (writes them into meta).

D-A18 (PLAN §22 and amendments):
- `verdict` loads four model dirs (pretrained / instruct / mamaylm-9b / bggpt-9b), 8 languages, NTREX and WMT24++.
- Gates before any numbers: eager <1e-3, rotation meta 0/0, KL falls with L, identical tokens on all 4 models
  (in particular pretrained == instruct), same GPU/torch/transformers on all 4, NLL on WMT24++: taught language
  lower in model than in instruct and than in sibling; English NLL in pretrained lower than in instruct.
- Verdict per model (MamayLM UK, BgGPT BG), corpus, base (pretrained/instruct): 1/2 log2(KL_base/KL_model) at u16,
  no clipping, paired window bootstrap (10,000, default_rng(0)); `подешевшала` lo>0, `подорожчала` hi<0, else
  `не встановлено`. With-English-anchor measure is printed beside. Per-corpus verdicts and worst summary;
  `на 9B спад є і проти pretrained бази` only if both models are `подешевшала` on both corpora; otherwise
  `лише в <model>`. Sibling 9B on the same card under §15 is printed beside and compared with L40S
  `cache_siblings.json`, disagreement flagged equally prominently.
- `memory-probe` runs the longest Gemma-2 WMT24++ window (ell, window 5, 719 tokens) and reports peak memory
  or OOM -> recommend A100-40GB.

D-A19 (PLAN §23 + agy review):
- Rotations are `--rot-pre 1` and `--rot-pre 2` with `rot_seed 0` (not `--rot-seed`); verification requires
  meta rot_pre == k for k=1,2 (and 0/0 for rotation 0), eager gate, KL monotone, same GPU/versions across all
  rotations/models, 7B on L4.
- §15 rule per pair/corpus/rotation: `не повторено` checked first (hi(mean)<0.12), then `повторено` (both
  language lo>0), else `невизначено`.
- Stability across both corpora: both new rotations repeated -> `стійко до обертання`; any `не повторено` ->
  reported with rotation number and corpus; otherwise `невизначено для обертання k`. Beside: max|effect(k) −
  effect(0)| and mean of three rotations.

## Fixes after agy DA18_DA19_CODE_REVIEW (25.12)

1. Measurement now takes `--ids-group` (required/inferred: gemma2 for Gemma-2 models, mistral for Mistral/Bielik/LeoLM)
   and stores it in meta; `verdict_a18`/`verdict_rot` verify it. `bits_da16.measure_model` has `--rows` (default 5)
   and batches scheme rows like bits_measure.py; `memory-probe` uses the same `--rows`.
2. Unified loader: compact `windows.csv` (`kl`, `nfp`, variant a), our `windows.csv`, and raw `<corpus>_<lang>.csv`
   folders all load; meta parser reads `eager_max_abs_dlp` from top level or `max` over `runs[corpus_lang]` and fails
   when missing; `rot_pre/rot_seed` read from `args` or top level; GPU/torch/transformers parsed from `info`/`gpu_name`.
   For 9B all rotations require identical hardware; for 7B rot1/rot2 must share exact GPU/torch/transformers and all
   three must be exactly `NVIDIA L4` (L40S rejected); rot0 version differences are logged separately.
3. `verdict_rot` now fails the gate on missing languages, checks identical token counts `n` across models/rotations,
   reports `max_abs_diff_vs_rot0` from point estimates (row 0), not over bootstrap tails, and keeps CI of the difference.
4. `verdict_a18` checks the exact set of four model dirs, guards all required WMT24++ keys/languages before NLL,
   adds `verdicts_inst`, L40S-instruct comparison, and the exact §22 wording when there is no fall against the
   pretrained base.
5. Selftest: real `BM.ROT_PRE` 0/1/2 matrices orthogonal and distinct; real compact `bielik-7b` windows/meta load;
   corrupted `runs[*].eager_max_abs_dlp` caught; missing model, missing language, different tokens, L40S rejected.

## Second pass after the first patch (25.12)

- Fixed a real runtime bug in `bits_da16.measure_model`: the parameter `rows` was overwritten by the FP scheme
  list before batching; batches are now built by `scheme_batches_of(schemes, rows)` with `rows = schemes per batch`
  exactly like `bits_measure.split_rows` (`fp` row added in each batch). Selftests cover rows=5 and rows=1.
- Compact `windows.csv` contains `variant` `a` and `b`; `load_windows` now keeps only `variant == "a"`.
  This is covered by a synthetic mixed-variant test and the real `bielik-7b` compact file.
- `load_measure_dir` uses the same parser for compact `windows.csv` and raw `<corpus>_<lang>.csv` files.
- `meta_eager` in `runs[...]` format now requires every requested `corpus_lang` run to have a numeric
  `eager_max_abs_dlp` (missing field is a gate failure rather than being skipped).
- `verdict_rot` checks the manifest `lang` field and exact keys `0/1/2`; eager is checked for both corpora and the
  three needed languages.
- D-A16 selftest PASS 25/25, D-A18/D-A19 selftest PASS 28/28.

## Third pass after agy review at 8dacda19 (25.12)

- `load_windows` already skipped non-`a` variants from 4a150c36/92354a9f; now the check is exactly
  `"variant" in r and r["variant"] and r["variant"] != "a"` and the selftest asserts the real compact
  `bielik-7b` values: `ntrex pol fp n sum == 14055`, `pol u16 kl == 41.429` (tol 1e-3), `eng u16 kl == 54.3395`.
- `load_measure_dir` already uses `D16.load_windows` for raw `<corpus>_<lang>.csv` (so `fp` is kept);
  added a selftest that loads a synthetic raw `ntrex_pol.csv` and asserts `fp` and `u16` are present.
- `--rows` now means total rows in a batch including `fp`: `batch_schemes_for_rows(rows) = max(1, rows - 1)`;
  `measure_model` and `memory_probe` use the same helper. Tests: rows=5 gives batches of 4 schemes (+fp = 5 rows).
- `verdict_a18` requires `ids_group == "gemma2"` strictly (missing ids_group fails the gate).
- D-A18/D-A19 selftest PASS 31/31, D-A16 PASS 25/25.
