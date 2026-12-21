# E13-L: grid C of the E13 plan on the large dense models of set L (Colab A100) — plan and amendment, written 19 Dec 2026, evening

Written **before any score of E13-L exists** (the first E13-L score file is produced after the commit of this file). Author: the Colab agent (branch `claude/2026-12-19-colab`). Later changes are amendments
`# Amendment E13L-A<n>` appended below, each committed before the data it concerns; a change made after a result is known says so. The files of E13 (`claude/2026-12-20-e13`) and of T53 are only read.

## 0. The plan this block follows

| What | Value |
|---|---|
| E13 plan | `results/2026-12-20_e13/PLAN.md` on `origin/claude/2026-12-20-e13`, commit `142bf18d18b323d0229a8af8cd1a6d3db34c7b92` ("E13: pre-registration (coordinator plan)"), 105 lines, sha256 of the file `087cb48fa3be5222d85c6f7c55062046a3d3e2bc1ecf38a89f1832d46a080a2a` |
| Task given by the owner | "E13-L": set L of that plan (Qwen2.5-14B, Qwen2.5-32B, Gemma-2-27B-IT), grid C x main + extended languages + Japanese, Colab A100, weights and procedure as in C5; table `table_e13_large.csv` in the format of section 6 of the plan; limit 40 units; a cell already computed in C5 / C5-B is taken from its score file and marked |
| Sections of the E13 plan used here | 2 (engine, types, rotation, grid C), 3 (languages), 4 (set L), 5 (metrics), 6 (table), 10 (budget, cut order), 11 (not claimed) |
| Sections **not** applied here | 7 (selection rule) and 8 (verdicts S1-S4) belong to the coordinator and need set G / set S; 9 (the tool `kvselect`) is not mine. This block delivers the table and descriptive numbers only |

## 1. What is scored

- **Models** (dense, as in C5; revisions and shard hashes in `results/2026-12-19_realkv_large/sources.json`; weights Q8_0 converted by commit `7b923e6` of `convert_hf_to_gguf.py`, as in C5 and C5-B): `qwen2.5-14b` (base), `qwen2.5-32b` (base), `gemma-2-27b-it` (instruct: the only form in set L; recorded). Order 14B -> 32B -> Gemma.
- **Engine and device:** llama.cpp `7b923e6`, the scorer of T53 (`1f62af8`), FA on, CUDA build `sm_80` as in C5 (backend label `cuda-a100`), A100-SXM4-40GB asserted at setup; nothing is scored on another GPU type.
- **Grid C** (E13 plan section 2): `f16/f16` (rot = na), and `q8_0/q8_0`, `q8_0/q4_0`, `q4_0/f16`, `f16/q4_0`, `q4_0/q4_0`, each with rot `on` (the default; the variable unset) and `off` (`LLAMA_ATTN_ROT_DISABLE=1`, set explicitly in the environment of the scoring process, backend label `cuda-a100-rotoff`) = 11 configurations. Every call is checked in its RAW log: rot off needs `n_rot_k = 0`, `n_rot_v = 0` and the line "attention rotation force disabled", on every context; rot on needs `n_rot_k > 0` somewhere and no "force disabled" line; otherwise the model is stopped (as in C5-A1).
- **Languages** (E13 plan section 3; FLORES-200 devtest, archive sha256 `b8b0b767...011f6` = the one of T53): main `eng deu ukr bul pol ces tur ell`, extended `fra kaz fin kat arb hin zho`, one-off `jpn` (descriptive only). Tiers of the job: main (de bg pl cs tr el), extended (fr kk fi ka ar hi zh), Japanese; EN and UK come from C5 / C5-B (section 3).
- **Windows and ids** (E13 plan section 3 says the way of cutting must be described; the coordinator's own description, if it comes, is read before the data and followed — see section 7): the **32 windows of T53** (`scripts/prepare_h3_flores.py`; sentences `sent_start..sent_end-1` of the devtest, `.strip()`ped, joined by one space), **the same sentence ranges for every language**, encoded with the tokenizer of the family (`add_special_tokens=False`, BOS prepended: 151643 for Qwen, 2 for Gemma-2), by `scripts/prepare_e13_large_ids.py`. **Controls (passed): the EN and UK ids files of both families are byte-identical to the committed ones of T53** (`results/2026-11-24_agent2/H3/flores_qwen_{en,uk}.ids`, `results/2026-12-19_realkv/ids/flores32_gemma-it_{en,uk}.ids`); the tokenizers are those of the pinned revisions of Qwen2.5-14B (`c0382117...`) and of the mirror `unsloth/gemma-2-27b-it` (`3f289bc0...`, the hash in T53's meta). Files: `ids/e13l_<family>_<lang>.ids` (ids only), `ids/meta_e13l_<family>.json` (counts, per-window characters, sha256); raw text is not committed.
- **Length rule, a deviation from the "T53 way" that the languages force:** the scorer has `n_ctx` 512, and T53 packed the sentences so that EN/UK stay <= 511 tokens. With the same sentence ranges the other languages can be longer. A window with more than 511 tokens is **cut at a token boundary that is also a character boundary** (largest k <= 511 such that the text prefix re-encodes to exactly the first k ids); its text for that language is the prefix and `n_chars` counts the prefix. Cut windows (of 32): Qwen family: `ell` 32 (characters kept 56.2%), `kat` 32 (52.8%), `hin` 32 (62.8%), `kaz` 26 (90.9%); Gemma-2 family: `kat` 32 (76.5%); no other language is cut. So for these languages `rel`, `R` and `dnll_char` describe the beginning of each window, not all its sentences; the table says it (`n_chars`, `n_tokens`) and the report gives the share.
- **V1** (E13 plan section 3): per (model, language), on the 16 languages: ids = HF encode of the text (also for the cut windows), GGUF detokenization equal to HF's, `llama_tokenize` of the text equal to the ids (`realkv_v1_tokens.py` of T53). A pair that fails has no rows. **V2-lite:** not run on the E13 windows; the column `v2lite` carries "inherited: C5 V2 legacy <status>" (14B and 32B: V2 against HF on FLORES-32 EN/UK windows passed, C5; Gemma-2-27B-IT: passed on flores11 EN/BG, not run on these windows). If the owner wants V2-lite on the E13 windows, it is a separate step (Gemma about 16 min of CPU, 32B about 14 min).

## 2. Cells reused

For each model, `en` and `uk` in the six configurations of grid C (`f16/f16`, `q8_0/q8_0`, `q8_0/q4_0`, `q4_0/f16`, `f16/q4_0`, `q4_0/q4_0`) were scored in C5 (rot on, `59c8b6a`) and are scored in C5-B (rot off) with the same ids files, 32 windows, `n_ctx` 512, the same build and the same device type. **Those cells are not recomputed**: the script `scripts/e13_large_table.py` takes the score file of C5 (`source = c5`) or C5-B (`source = c5b`), after checking that its header has the same `ids_sha256`, 32 windows, the pinned commit and the backend label of the rot state; otherwise it stops. The windows of the new languages are scored in new calls (`source = e13l`). Rows of EN and UK of C5 / C5-B are from another VM session than the rest; this is visible in the column `source` and in `meta/`; the `f16/f16` identity check of C5-B (bit equality with C5) tells whether it matters. Nothing is taken from T53, survey or other agents here.

## 3. Statistics and table

As in the E13 plan sections 5 and 6 and as T53: pooled over windows; 10 000 paired bootstrap resamples of window indices, seed 0, one index set for every cell; 95% percentile intervals. `rel` = 100 x sum(NLL_c - NLL_base) / sum(NLL_base) in percent of the model's own `f16/f16` (same device, weights, language); `dnll_char` = sum(NLL_c - NLL_base) / characters of the scored text (nat/char); `R` = rel_L - rel_EN (pp) in the same model, rot, K, V. Columns exactly those of section 6; `bytes_per_token` = n_layer x n_kv_head x head_dim x (bK + bV) / 8 with 8.5 and 4.5 bits for q8_0 and q4_0; `scripts/e13_large_table.py` also writes `kv_bytes_check.csv` (the formula against the `KV buffer size` of the llama.cpp log for every pair of types, E13 plan section 2). Output: `results/2026-12-19_e13_large/table_e13_large.csv`. The script was tested on the committed C5 scores of the 14B model (it reproduces `rel` +0.367% [0.160, 0.581] and R +0.585 of C5 for `q4_0/q4_0` on UK) before the first E13-L score.

## 4. Budget, estimate, gate, cut order (E13 plan section 10)

Limit **40 units** for E13-L (the owner: <= 40; the session ceiling is 130; before C5-B the balance was 540.67, session spent 57.58). Units are tracked as wall time of the VM x 9.59 per phase (the phases of a shared VM are in the report; setup and build of a VM shared with C5-B are charged to C5-B), with `colab usage` before and after.

**Estimate (not measured; from the throughput of C5 on this device):** tokens scored per model = 11 passes (6 rot on + 5 rot off) x the tokens of the 14 new languages = 11 x 166 122 = 1.83 M for the Qwen family, 11 x 137 379 = 1.51 M for Gemma-2. Throughput in C5: 14B about 1050 tokens/s, 32B about 680, Gemma-2-27B about 590. Scoring: 14B 29 min, 32B 45 min, Gemma 43 min = about 1.95 h = **about 19 units**; plus about 1 min of V1 and a few minutes of model loads per model; plus **about 8 units** (0.87 h) if a model must be downloaded and converted again because its GGUF was not kept from C5-B. Total expected **19-28 units**, uncertainty +-40%.
**Gate:** a model is started only if (units spent in E13-L so far) + 1.3 x (its estimate) <= 40. **After the first model (14B) the estimate is replaced by the measured one in an amendment (E13L-A2), committed before the data of the second model.** A model that takes more than 2 x its estimate is stopped and recorded as incomplete; at 40 units the VM is stopped.
**Cut order** (E13 plan section 10: main -> extended -> Japanese, and the models in the order 14B, 32B, Gemma): if a gate fails, the Japanese tier is dropped on the models not yet started, then the extended tier, then the model itself is dropped; every cut is an amendment committed before the data it concerns and says what is missing in the table. Nothing is cut inside a tier. The Japanese rows are one-off and descriptive.

## 5. Where it runs

The VM of C5-B (A100) if it is still up and the plan, the ids and this file are committed and pushed (they are); the GGUF of a model kept from C5-B (`KEEP_GGUF=1`) is used, otherwise the model is downloaded (sha256 against the Hub) and converted again by the same commit; the tensor signature of the new GGUF is compared with the one of C5 (`meta/<model>.json`) and both are recorded. The weights in bf16 are deleted at once after the conversion. No VM idle: the VM is stopped when the last needed score is packed and downloaded (zip sha256 on the laptop = on the VM after every model). Raw text of FLORES is uploaded to the VM for V1 and is never committed. Only scores, ids, JSON, trimmed logs and the CSV enter the repository.

## 6. Not claimed (written before the data)

Anything about a rule S1-S4, about the choice of a configuration (`kvselect`) or about the violation of a budget: those rules and tool belong to the coordinator, need set G, and are not applied by me; at most the report shows descriptive numbers of this table, labelled as such. Anything on languages whose windows were cut as if they covered whole windows (section 1); any statement about Japanese other than the numbers; any comparison across devices or with rows of other sources beyond the `source` column; a causal statement about why rotation or size matters; `q5_1` and the 16-configuration grid G (not part of grid C); anything about a model that was not run or was cut.

## 7. Open points that the coordinator or the owner may change (before the data, by amendment)

1. **Windowing.** The way the coordinator will describe in the amendment A1 of E13 (`origin/claude/2026-12-20-e13`, not there at the time of writing: the branch holds the plan only) may differ from section 1 (for example, windows packed again per language). If an E13 amendment on corpora appears before my first E13-L score, I read it and follow it, with an amendment here; if it appears later, the owner decides whether E13-L is repeated.
2. **V2-lite** on the E13 windows (section 1) is inherited, not run.
3. **Cell reuse** from another VM session (section 2).


# Amendment E13L-A2: windows without truncation, per the coordinator's amendment A1 (written 19 Dec 2026, evening; committed before any score of E13-L)

**The amendment followed.** A1 of the E13 plan is now on `origin/claude/2026-12-20-e13`: commit `5763b847d2aeb3d90033a8feb567ebaeaec4ead2`, sha256 of
`results/2026-12-20_e13/PLAN.md` at that commit `90e58657be47e22d47719bdbcb5d7309c9d3f910b2ad9971aa3d756edd5879c1` (read in full before this file was
written). Its words: the same 32 T53 FLORES-200 devtest windows for every language (sentence ranges of `flores_windows_meta.json`, `.strip()`, joined by one
space, BOS as in T53), **no truncation**, `n_ctx` for each (model, language) pair is the smallest multiple of 256 that fits the longest window, `n_ctx` is an
extra CSV column after the columns of section 6, and the ids built with truncation are rebuilt. Section 1 "Length rule" of this plan is thereby **superseded
and stays as written** (no cut happens; the `n_chars`/`n_tokens` columns now describe whole windows for every language); the token counts of section 4 are
superseded by the numbers below.

**Ids rebuilt (before any E13-L score).** `scripts/prepare_e13_large_ids.py` no longer cuts (`encode_cut` and `MAX_TOK` removed); the ids of
`results/2026-12-19_e13_large/ids/` are regenerated. Changed files: `e13l_qwen_{el,hi,ka,kk}.ids` (all 32 windows each, previously cut), `e13l_gemma2_ka.ids`,
and the two metas. The controls are re-run and pass: the EN and UK ids of both families are byte-identical to the committed T53 files — truncation never
touched them (longest window with BOS: EN 250, UK 512 tokens), so **section 2 (cell reuse from C5 / C5-B) stays valid unchanged**.

**The `n_ctx` column, and how the scorer's per-call `n_ctx` relates to it (written before the data).** The scorer of T53 chooses `n_ctx` **per call**, not per
language: the longest window among all languages of the call, rounded up to a multiple of 256 (`tools/llamacpp_score/llamacpp_score.cpp` at the pin,
`n_ctx = (longest + 255) / 256 * 256`; `n_ubatch` defaults to `n_ctx`). The calls of the job remain per tier (main 6 languages, extended 7, japanese 1) as
section 1 says: per-language calls would multiply the model loads by five for a zero numeric difference — every window is an independent sequence scored in
an emptied cache, so the numbers depend on `n_ctx` only through `n_ctx` >= window length. The **CSV column `n_ctx` (last column, after `v2lite`) carries the
per-(model, language) value of A1**: the smallest multiple of 256 that fits the longest window (ids including BOS) of that language, computed by
`scripts/e13_large_table.py` from the rebuilt `ids/meta_e13l_<family>.json`. The score-file header carries the call's maximum; the table script checks
`header n_ctx >= column` for every row (recorded in `reuse_check.json`).

Per-language `n_ctx` (longest window with BOS in brackets), from the rebuilt metas — Qwen family: en 256 [250], de 512 [338], uk 512 [512], bg 512 [480],
pl 512 [393], cs 512 [432], tr 512 [350], el 1280 [1040], fr 512 [350], kk 768 [637], fi 512 [421], ka 1280 [1114], ar 512 [387], hi 1024 [937], zh 512 [259],
ja 512 [336]; Gemma-2 family: en 256 [250], de 512 [287], uk 512 [363], bg 512 [359], pl 512 [330], cs 512 [316], tr 512 [325], el 512 [495], fr 512 [300],
kk 512 [495], fi 512 [359], ka 768 [768], ar 512 [356], hi 512 [401], zh 512 [257], ja 512 [293].
Call-level `n_ctx` the scorer will log: Qwen main 1280 (el owns it), extended 1280 (ka), japanese 512; Gemma-2 main 512 (el), extended 768 (ka), japanese 512.

**Checked locally before the data (CPU build of the pinned commit, `~/tenzo-refs/llamacpp-build-cpu`, Qwen2.5-1.5B Q8_0, one window — the longest Qwen `ka`
window, 1113 tokens + BOS):** the log says `longest window 1114 ids, n_ctx 1280`, the score header `n_ctx=1280 n_ubatch=1280`, the `KV buffer size` line is
present, exit 0. `--n-ubatch` is not changed anywhere (the default `n_ubatch = n_ctx` is what C5 and T53 used).

**Table script.** `scripts/e13_large_table.py`: the new last column `n_ctx` as defined above; `kv_bytes_check.csv` takes the call's `n_ctx` from the log's own
`[llamacpp_score] ... n_ctx N` line (the C5 / C5-B logs of the reused EN/UK cells have 512 there and keep it), and a `n_ctx` column is added to that CSV.
Smoke-tested on a synthetic copy of the committed C5 scores in `/tmp` (never committed, fake `ka` rows patched into the header of a copy of a UK score file):
14 rows, every header check passes including `n_ctx header >= column`, all 5 `KV buffer` lines of the committed C5 log match the formula at `n_ctx` 512.

**Estimate superseded (still not measured; the measured amendment after the first model replaces it).** Tokens per pass over the 14 new languages: Qwen
204 820 (was 166 122, +23.3%: el 29 142, ka 30 951, hi 26 054, kk 17 683 untruncated), Gemma-2 142 404 (was 137 379, +3.7%: ka 21 377). At the C5
throughputs (14B about 1050 tokens/s, 32B about 680, Gemma about 590): scoring 14B about 36 min, 32B about 55 min, Gemma about 44 min, together about 2.25 h
≈ 21.6 units, plus V1 on 16 languages, the rot probes and the model loads — about 24 units for the whole E13-L scoring phase, within the 40-unit limit with
the same gates and the same 2x stop rule. The quadratic attention term on the longer windows (up to 1113/768 tokens for ka) adds a few percent on
el/ka/hi/kk; it is inside the +-40% uncertainty of section 4 and is replaced by the measured numbers after the first model. Downloads are unchanged
(`KEEP_GGUF=1` from C5-B; a re-download remains the +8-unit contingency of section 4). Nothing else changes: models, order, tiers, cut order, reuse,
statistics, and the "not claimed" list of section 6 (which no longer needs the cut caveat: no window is cut).


# Amendment E13L-A3: pooled-sum CSV, inherited V2-lite and the n_ctx verification of the A100, per the coordinator's amendment A3 (written 21 Dec 2026; committed before any score of E13-L)

**The amendment followed.** A3 of the E13 plan is on `origin/claude/2026-12-20-e13`: commit `8842de2` (the text of A2, A3, A4), sha256 of
`results/2026-12-20_e13/PLAN.md` at that commit and at the tip of 21 Dec evening (`15b2854`) `3f8aea8b41b2939702abc57e1eb73649011730dac2e2286a39e124561ea325b4`
(read in full before this file was written). Of the same commit, A2 (the S3 source priority of the coordinator's own verdicts) and A4 (S1-V on a held-out
NTREX corpus, set G) change nothing in this table: both are the coordinator's. The coordinator's tools were updated for A3 by their commit `d05a710` (read
before this amendment was finished): `tools/kvselect/kvselect/core.py` accepts the exact token `pass_inherited` in `is_pass` and marks inheritance in the
tables; `scripts/analyze_e13.py` gates on it and reports `n_v2lite_inherited`; their `core.n_ctx_rule` implements the acceptance rule and the two-n_ctx
check from CSV rows. Points 1-3 of A3 concern exactly the CSV this block writes.

1. **Pooled sums (A3 point 3).** Only two columns change: `nll_base` and `nll` of `table_e13_large.csv` are from now on the **pooled sums of the NLL of the
scored tokens of the 32 windows, in nats** — the convention of T54 B-A6 item 5, which the committed `scripts/analyze_e13.py` expects by default
(`--nll-units pooled`) and enforces with a loud detection assert. Until this amendment the script wrote the per-token mean; `rel`, `dnll_char`, `R` and every
interval are ratios of the same per-window sums, so **every other number of the table is byte-identical**. Smoke-tested again on a synthetic copy of the
committed C5 scores (never committed): 33 rows, the synthetic `ka` rows reproduce the E13L-A2 smoke values of `rel` (+0.367% [0.160, 0.581]) and `R`
(+0.585) exactly, `nll_base` = 24 244.6589 and `nll` = 24 333.6807 (the synthetic `ka` `q4_0/q4_0` row) equal the pooled sums recomputed from the score
files to 1e-6, and the consumer's median-ratio detection classifies the file as `pooled`.

2. **V2-lite inherited (A3 point 2).** This supersedes the V2-lite sentence of section 1 (which stays as written): V2 is still not run on the E13 windows.
The `v2lite` column of every row of a model is from now on the **exact token `pass_inherited`** — A3: «для гейтів воно рівнозначне pass», and the
coordinator's tools mark it (`is_inherited_v2lite`) — when **all** the conditions of A3 point 2 hold; nothing else ever enters the column. The conditions are
checked by `scripts/e13_large_table.py` (`v2_inherited`, the outcome with the failed condition goes into `reuse_check.json` under `v2_inherited`):
   (a) the C5 V2 `legacy` status of the model is `passed` (14B and 32B: flores32 EN/UK; Gemma-2-27B-IT: flores11 EN/BG — `validation/v2_status.json` of C5,
       the base key; no other diagnostic is required);
   (b) the Q8_0 GGUF of the C5-B and E13-L runs has the tensor signature of the C5 one, as the job records in both metas
       (`steps.convert.tensor_signature_equal_c5` of C5-B, `tensor_signature_equal_c5` of E13-L) — the EN/UK cells of the table come from the C5-B run, so
       both links of the chain C5 -> C5-B -> E13-L must close;
   (c) the f16/f16 EN and UK of the C5-B run equal the committed C5 ones, re-checked here from the score files of both trees (not from the job's meta):
       **bit-identical means the lp values agree exactly window by window (max |dlp| = 0), the `w` timings ignored**; if not bit-identical, the alternative
       of A3 applies — the pooled-NLL ratio in **[0.999, 1.001]** (not the [0.9999, 1.0001] of the n_ctx check: a different thing). For the Gemma family the
       condition is checked on both corpora: flores32 EN/UK (the corpus of the reused cells) and flores11 EN/BG (the corpus on which its V2 legacy actually
       passed) — both are scored by C5-B and committed, the check is cheap and closes the letter of A3 for the inherited run.
   The E13-L side of "this run = that run" is witnessed without rescoring EN/UK: the tensor signatures of (b) plus the n_ctx check of point 3 below (the
   f16/f16 EN and UK of this very session at call `n_ctx` 1280 against the committed C5 at 512). If a condition fails — or a tree, meta or score file the
   conditions need is missing at the time the table is built — the column carries `fail_inherited_conditions` (or `not_run` when C5's V2 legacy itself did
   not pass): never a silent `pass`; `reuse_check.json` names the failed condition and the report carries it loudly, because the rows of the model then
   leave the coordinator's S1-S4 through their gate (E13 plan section 4: a model whose V2-lite does not pass is excluded). The decision is the owner's.
   No condition beyond (a)-(c) is added. **State at the time of writing:** the C5 V2 legacy status of all three models is `passed`; the C5-B `rotoff/` tree is
   not in the repository yet (C5-B has not run) — its metas and identity files arrive with its collection, and the rule above is what the table script
   enforces on them when it runs.

3. **n_ctx (A3 point 1).** Rows keep being accepted with the call's `n_ctx` >= the A1 value of the (model, language) pair — the header check of E13L-A2
   (`header n_ctx >= column`, recorded in `reuse_check.json`); the coordinator's `n_ctx_rule` accepts them against their own `ids_meta.json` (verified
   against the values of E13L-A2 before this amendment). The verification of A3 point 1 for the **A100** — no run of it exists; the B-A6 check was on the
   laptop CPU — is added to the job: on the first model only (`qwen2.5-14b`; the orchestrator passes `NCTX_CHECK=1`), after V1 and before the grid, one extra
   `f16/f16` call with `[en, uk, el]` (el owns the call `n_ctx` 1280) scores the 32 EN and UK windows at `n_ctx` 1280, and their pooled-NLL ratios against
   the committed C5 f16/f16 EN/UK of the same model (`n_ctx` 512) must lie in [0.9999, 1.0001]. The pair (512, 1280) is the largest n_ctx step this table
   mixes on the A100 and exactly the pair of every `R` (EN/UK cells reused from C5/C5-B at 512, the Qwen tiers at 1280); one model per device is what A3
   asks, and the B-A6 precedent (their Greek call carried EN) is repeated. **The evidence lives in `meta.json` (`nctx_check`) and in the report, never as
   an extra CSV row**: the consumer's `table_for` breaks on a duplicate (configuration, language), and their paired-row check on this table is
   `not_applicable` by construction (one EN f16/f16 row per model) — said here so nobody looks for the pair in the CSV. If the check fails, the stage
   **stops before the grid** (a grid scored on a false premise would be waste): a disambiguation call `[en, uk]` (uk owns `n_ctx` 512) on the same VM
   compares EN/UK at 512 with the committed C5 ones — identical there means a genuine n_ctx effect, and the rows of the device would be recomputed per A1
   (a separate amendment, an owner decision); different means the session or the build does not reproduce C5, and the run stops and is reported. Both
   outcomes reach the report; nothing is asserted silently. Bonus, free of charge: the call's el f16/f16 at 1280 repeats the main-tier el base at the same
   call `n_ctx`; the job records `el_repeat_bit_identical`. The check adds about 34k tokens of f16/f16 scoring (well under a minute on the 14B) — no
   material change of the estimate of E13L-A2.

Nothing else changes: models, order, tiers, cell reuse, the bootstrap and its seed, `kv_bytes_check.csv`, the estimate and gates of E13L-A2, and the "not
claimed" list of section 6. No row is added to or removed from the table by point 3.
