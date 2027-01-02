# D-A22 code (part B and part A)

Rule: `results/2026-12-22_support/PLAN.md` on `claude/2026-12-22-bits @ 7fe68dc5`, last three
D-A22 records (02.01 02:25, 02:29, 02:33; amendments 1–9 take precedence).
Status: **code only, no GPU and no measurement launched**. No accuracy or gate numbers of real
models exist here.

## Files

- `scripts/bits_da22_ids.py` — builds the full NTREX / WMT24++ windows and token ids.
- `scripts/bits_measure.py` — extended states/columns for part B (still compatible with the old
  corpora): schemes `fp,u16,u8`, regime `legacy32`, new per-window columns
  `correct_fp`, `correct_q`, `correct_to_incorrect`, `incorrect_to_correct`; all old KL columns
  remain. New stages `ntrex_full` and `wmt24pp_full`, `--ids-dir`.
- `scripts/bits_da22.py` — part B gates, document bootstrap and verdict.
- `scripts/bits_da22_mmlu.py` — part A runner (probe/check/main modes), package gate, analysis
  (accuracy gate, verdict, probe R).
- `results/2026-12-25_ds/da22/ids/`, `ids_meta.json` — full ids and metadata (ids, hashes,
  document numbers, segment indices only; no texts).
- `results/2026-12-25_ds/da22/TOKENIZER_CHECK.json` — answer-token check for the 12 tokenizers.

## Part B windows

`python scripts/bits_da22_ids.py --ntrex-refs ~/tenzo-refs/datasets/ntrex128 \
  --wmt-data DIR --tok gemma3=... gemma2=... mistral=... llama2=... --out results/2026-12-25_ds/da22/ids`

Rule: documents in file order, inside a document consecutive segments until the English text has
≥ 850 characters, a new window starts at the next segment, the remainder of a document shorter
than 850 characters is discarded. The 32 already measured windows keep their original order and
are the first 32 lines; the new windows follow in document order.

- NTREX: 214 windows = 32 old + 182 new.
- WMT24++ (`google/wmt24pp @ fd7405c06494bc66a57b25f55d217a72f96e60dc`): 118 windows = 32 old +
  86 new.
- Every new file's first 32 lines are byte-identical to the committed 32-window ids (asserted
  by the builder for all four tokenizer groups and all selected languages).
- Tokenizer groups and languages (five per group: two taught + the three placebo languages from
  amendment 4): `gemma3` ukr/bul/ell/tur/pol; `gemma2` ukr/bul/deu/ell/pol;
  `mistral` pol/deu/tur/ukr/ces; `llama2` pol/deu/ces/ell/ukr.
- Four sibling pairs (8 adapted models): 4B mamaylm-4b/bggpt-4b, 9B mamaylm-9b/bggpt-9b,
  Mistral-7B bielik-7b/leolm-7b, Llama-2-7B qra-7b/leolm-llama2-7b.

## Part B measurement and verdict

Per model, for example:

`python scripts/bits_measure.py --model mamaylm-4b --device cuda --regime legacy32 \
  --stage ntrex_full,wmt24pp_full --langs ukr,bul,ell,tur,pol \
  --ids-dir results/2026-12-25_ds/da22/ids --out results/2026-12-25_ds/da22/measure`

The runner writes `<out>/<model>.legacy32/ntrex_full_<lang>.csv` and
`wmt24pp_full_<lang>.csv` with `n`, `kl_sum`, `top1_changes`, `correct_fp`, `correct_q`,
`correct_to_incorrect`, `incorrect_to_correct` (plus old columns), and `meta.json`.

`python scripts/bits_da22.py verdict --root results/2026-12-25_ds/da22/measure --out results/2026-12-25_ds/da22/B`

- Gate (PLAN 02.01 03:10): first 32 windows of every model/language/scheme `u16`/`u8`
  against the historical `windows.csv`: token count equal; sum log p without compression
  (`lp_fp_sum` vs `−nfp`) relative difference ≤ 1e-3 on every window; KL per cell
  (model, language, corpus, level; sum of 32 windows) `|½·log2(new/old)| ≤ 0.137` bits.
  Per-window KL and flip are written to the CSV without a threshold. A discrepancy stops the
  verdict and is written to `b_gate_old32.csv` / `b_gate_old32_cells.csv` with `B_VERDICT.json`;
  the threshold is not tuned. Cells absent from a historical CSV (Llama-2 on WMT24++ has only
  eng/deu/pol there, not ces/ell/ukr) are counted as `n_missing_old`, not as failures.
- Bootstrap: documents, not windows (amendment 5), 10 000 draws, seed 0; new windows only
  (`old=false`). Effect at u8 (3 bits) and u16 (4 bits, printed without verdict):
  mean over two taught languages of `loss(sibling) - loss(own)`, loss in percentage points =
  `accuracy(fp) - accuracy(compressed)`. Verdict branches (amendment 1/2): `повторено` if the
  lower bound > 0 for four pairs and for three without Mistral-7B (otherwise `лише за рахунок
  найсильнішої пари`); `протилежне` if upper < 0; `не повторено` if brother loss lower > 0 and
  upper(effect − 0.25 · brother loss) < 0, all inside the bootstrap; otherwise `не встановлено`.
  Placebo = largest contrast between two of the three named untaught languages; flip and the
  note `ефект менший за чверть втрати брата` (when the upper bound of effect − quarter brother
  loss is < 0) are printed beside. The 32 old windows are reported separately. A pooled
  combination of new NTREX + WMT24++ windows is printed without a verdict (documents resampled
  separately in each corpus, token counts summed).

## Part A Global-MMLU

Dataset `CohereLabs/Global-MMLU @ 0e619dbeb34206cd48705a1a0ea7fb21cae09993`, test split.
Filter: English formatted prompt length ≤ 600 characters (question and options with outer
whitespace stripped, lines `A. …` … `D. …`, `Answer:`): 11 185 questions; drop the 5 with a
different German answer: 11 180 questions. The loader asserts these counts on the real dataset.

Answer token check (core_ds_72): `encode(prompt + " A")` minus `encode(prompt)` after
`Answer:` must be one token with the expected id in every tokenizer. Expected ids are hard-coded
in `scripts/bits_da22_mmlu.py` (`EXPECTED_ANSWER_IDS`) for all 12 tokenizers; the runner checks
prefix + single token + expected id on **every** question and all four letters, stopping with
the question id on any mismatch. Isolated `encode(" A")` is recorded in `TOKENIZER_CHECK.json`
(it is two tokens in the SentencePiece-normalized bielik/leolm and Llama-2 tokenizers because of
the leading dummy prefix; in context after `Answer:` it is one token, as agreed in core_ds_72).

Modes (`--out` is this model's directory; files are `<out>/<lang>/<scheme>.jsonl`, each line
has `id`, `answer`, `logp_A..logp_D`, no text; `meta.json` has no text):

- probe: `--mode probe --model mistral-7b --device cuda --out .../probe/mistral-7b`
  defaults: pol+deu, 3000 questions, seed 0, `fp,u16,u8`, batch size 32, layer group 64; runs the package gate
  (200 questions of each language pooled, 400 question-responses) and prints R, accuracy,
  speed, D, net loss and k. Gate (PLAN 03:10): fp same answers and max |Δ log p| ≤ 1e-3;
  for u16 and u8 the median max |Δ log p| batched-vs-single ≤ 0.25 × median max |Δ log p|
  compressed-vs-fp (singles), both medians and numbers of different answers printed and stored
  in meta. `probe-report --dir .../probe/mistral-7b` also computes over the two languages
  together at 3 bits: D = changed correctness / changed answers (6000 responses), net loss,
  and k = loss / flip² with 95 % question-bootstrap bounds (10 000, seed 0), plus the separate
  condition `loss > 0 and upper k bound ≥ 0.4`. R = mean_{pol,deu} changed_answers_fraction /
  token_flip_fraction with NTREX u8 references 6.631092 % (pol) and 6.776659 % (deu).
- check: `--mode check --model <adapted> --langs <two taught> --device cuda --out .../check/<model>`
  defaults: fp only, 2000 questions, seed 0, batch size 32. `analyze-check --root .../check --out .../A_CHECK.json`
  computes the 10 000-question bootstrap lower bound of fp accuracy in the four cells of each
  pair (> 30 %, exactly 2000 questions per cell); an ineligible pair drops out, fewer than two
  eligible pairs → main is not launched.
- main: `--mode main --model <model> --langs <langs> --device cuda --out .../main/<model>`
  defaults: fp and u8, all 11 180 questions, batch size 32, layer group 64; runs the package gate by default
  (also for qwen3-8b-de / qwen3-8b-fr before their runs); resumes from the JSONL files after
  interruption; fp rows already written (same directory or `--reuse-fp DIR`) are reused and
  not recomputed. `meta.json` stores `batch_size` and `card`; a directory with existing results
  from another batch_size or card refuses continuation, and `--reuse-fp` refuses fp taken with
  another batch_size or card.
  `analyze-verdict --root .../main --check-json .../A_CHECK.json` requires the eligibility list
  from the check JSON; fewer than two eligible pairs stops. It asserts exactly 11 180 questions
  in every loaded cell and refuses the verdict if `batch_size` or `card` differ between the
  two models of a pair; a missing cell of an eligible pair stops with its name, while a missing
  or mismatched CoT-SFT row is only disabled (never changes the verdict). Verdict: mean over eligible pairs (3 bits), same branch order as B,
  with `без Mistral-7B` only printed beside; also mean without each pair in turn, separate
  pair languages, accuracy cells and `loss / (accuracy − 25 %)`, placebo ukr/fra and the same
  placebo warning; CoT-SFT is printed separately and never enters the mean or placebo.

## Speed: incremental append and layer-by-group scoring

- Results are appended one JSON line at a time after each question (flush per line, fsync every 100
  questions); the final file is rewritten atomically in stable question order at the end of the cell.
  On resume an unfinished last line is discarded and duplicate ids are dropped.
- `--layer-group N` (default 64; `0` = old per-batch path): for a group of questions the fp32 copy
  of each layer's weights is made once, every question goes through the layer separately with B = 1,
  and the fp32 LM head is cast once per group.  Supports llama, mistral (including its sliding-window
  mask) and qwen3.  When `--layer-group > 0`, the mandatory layer gate compares the first
  `--gate-questions` questions of every language in every scheme against ordinary single
  `score_batch`; log p must be exactly 0 and answers equal, otherwise the run stops.  `meta.json`
  records `layer_group`, `layer_group_gate`, `seconds_per_pass` for every cell and `commit`.

## Self-tests

- `python scripts/bits_da22.py selftest` — synthetic verdict branches and note, document
  bootstrap, old-32 gate (5 % single-window KL rounding passes, level shift u16→u8 and
  log-p mismatch fail, flip no threshold), combined NTREX+WMT24++ pooling, and an actual
  `bits_measure.py` run on a tiny Llama CPU model with the new full-window layout and columns.
- `python scripts/bits_da22_mmlu.py selftest` — synthetic A branches (without Mistral is not a
  condition), actual A runner on a tiny Llama CPU model with a synthetic 205-question dataset:
  probe (new package gate, both languages, three schemes, medians and counts), probe report
  with D/net loss/k, check, main fp reuse and resume; no-eligible/one-eligible stop, exact
  11180 assertion, batch_size/card mismatch refusal; checks that no question text is written.
- `python scripts/bits_da22_ids.py selftest` — committed full-window ordering/count checks.
