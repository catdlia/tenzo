# D-A16 second base: Qwen3-1.7B via `--base` (PLAN §26, 26.12)

`scripts/bits_da16.py` now accepts `--base llama-3.2-1b` (default) or `--base qwen3-1.7b`
(`Qwen/Qwen3-1.7B-Base @ea980cb0`, ids group `qwen_nobos`, bos none).

- `--base` is accepted by `prepare`, `train`, `measure`, `verdict`; explicit `--base-repo`, `--base-revision`
  and `--ids-group` flags also work (resolve_base; a Qwen3 repo/qwen_nobos resolves to qwen3-1.7b even without
  `--base`). Default is the old first base.
  Test `base_default_matches_explicit` and `base_first_bytewise_default` check that omitting `--base`
  gives the same token files and meta as explicit `llama-3.2-1b`; on the real committed ids the default
  evaluation 13-gram set is unchanged (flores 74765, ntrex 81688, wmt24pp 86795, matching first-base prepare).
- Qwen evaluation 13-grams: `build_eval_13grams(base=qwen3-1.7b)` reads committed `*_qwen_nobos_*.ids`
  (FLORES, NTREX, WMT24++; French excluded so the evaluation corpora stay the original 8 languages).
  Counts: flores 101253, ntrex 107553, wmt24pp 116443. WMT24++ qwen_nobos ids for EN/UK/BG/PL already
  committed with sha256 in `results/2026-12-22_support/wmt24pp/ids_meta.json` (all 9 languages;
  D-A21 French files too).
- Document lists: `prepare --base qwen3-1.7b --prior-docs DIR` reads the first-base
  `docs_sha256.json` or `meta.json["docs"]`; `prepare_data_reuse` walks the same stream in the same order,
  routes each first-base document hash to its slice, tokenizes it with Qwen3, and cuts to the new token
  budget. If a slice's first-base list is exhausted before its Qwen3 budget, the same stream continues
  after all first-base documents for that language (never taking another run's documents); duplicates
  and 13-gram evaluation overlaps are removed; zero final overlap and sha256 disjointness are asserted.
  `prior_docs_exact` records that every accepted prior document is an exact prefix of the first-base list
  in original order (continuation documents follow after the prefix).
- `train` records `base`, `n_docs` and `docs_overlap_with_llama_pct` in every `train_meta.json`; for the
  second base overlap is the share of the slice's documents present in the first-base list of that slice.
  `verdict` checks the expected base, so first and second base verdicts cannot be mixed.
- BG-2 cut analysis: with runs UK-1/UK-2/BG-1 only, E = 1/2[(UK1-BG1)+(UK2-BG1)], N = N(UK-1,UK-2)
  (mean of the two languages, formula §20/§26), max|N|=|N_uk|; tested in selftest `bg2_cut_three_runs`. `summarize-bases --first ... --second ...` implements §26:
  both repeated → «повторено на двох базах двох родин»; one → both verdicts + «на одній базі з двох»;
  otherwise both verdicts.
- Cost after the probe speed: `cost-plan --rate TOK/S` uses 9.59 units/h A100 and limit 165 units:
  full 495M tokens (probe 55M + 4×110M) + 2h measure + 0.5h weights; then cut weights, then BG-2
  (385M tokens), else «друга база: лише проба» (55M tokens). At the plan forecast 8000 tok/s:
  full = 188.8 units, without weights = 184.0, without weights and BG-2 = 145.5, probe only = 21.2
  → decision «вирізати ваги і BG-2 (розкид рецепта лише з UK)». At 13400 tok/s (first-base rate)
  full = 122.4 units → keep full. The probe's measured speed feeds the same function.
- Selftest `python3 scripts/bits_da16.py selftest`: PASS 36/36 including default byte identity,
  prior-doc reuse + continuation, base gate, base summary, cost cut order, micro_batch 4 vs 8, tiny
  Qwen3Config (qk_norm/head_dim/vocab) training, explicit base flags, BG-2-cut three-run analysis and
  all earlier first-base tests.
