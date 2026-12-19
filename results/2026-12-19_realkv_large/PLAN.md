# Plan C5: KV-cache grid of llama.cpp on large dense models (A100, Colab), written 20 Dec 2026 about 00:30 UTC

Committed before any score of these models with a quantized KV cache exists. Amendments are appended as `# Amendment C5-A<n>` and
committed **before** the data they concern. Nothing below is changed in place after the first run. Author: the Colab agent (branch
`claude/2026-12-19-colab`); the files of T53 (`claude/2026-12-19-realkv`) are read, never edited.

## 0. Question, scope, and what this plan is not

T53 (`results/2026-12-19_realkv/`, plan and report read at commit `1f62af8daed4b266d350f15f5bd150d39b23dbdd`) ran the real KV-cache types
of llama.cpp on models up to 9B: on Gemma-2-9B-IT, MamayLM, BgGPT (and EuroLLM-1.7B) `q4_0/q4_0` costs at most about 0.4% NLL with no
detected inequality; on Qwen2.5 (1.5B; 7B, whose V2 failed against the planned reference) a `q4_0` **K** cache collapses the model.
**Question of C5: do these two behaviours persist as the size grows?** Only **dense** models; no MoE. Only next-token NLL on FLORES
windows is measured; nothing about tasks.

Differences from T53 that must stay visible: (1) **device**: T53 ran on a Kaggle T4 (CUDA) and on CPUs; every run here is on one Colab
**A100-SXM4-40GB** (`backend` label `cuda-a100`, CPU arm `cpu-avx2-colab`); rows of different devices are never mixed in one row or one
verdict, and the size trend against T53's 1.5B/7B is a descriptive cross-device comparison (section 5). (2) The CUDA build is for
`sm_80` and has flash-attention kernels for exactly the seven pre-registered K/V pairs (T53 had `q5_1/q5_1` too). (3) llama.cpp
quantizes every position (no sinks, no recent window), as in T53.

## 1. Pins

| What | Value |
|---|---|
| T53 code (scorer `tools/llamacpp_score/`, `scripts/realkv_v1_tokens.py`, `scripts/realkv_v2_compare.py`, `python/tenzo/kv` with the `legacy` and `legacy32` regimes, committed ids) | commit `1f62af8daed4b266d350f15f5bd150d39b23dbdd` of `claude/2026-12-19-realkv`, checked out on the VM; the commit goes into every `meta.json` |
| llama.cpp | tag `v1.2.0`, commit `7b923e60af99239b876f33c192b736623ab573cf` (same as T53), CUDA build `-DCMAKE_CUDA_ARCHITECTURES=80 -DGGML_CUDA_FA_QUANTS=f16-f16,q8_0-q8_0,q4_0-q4_0,q4_0-f16,f16-q4_0,q4_0-q8_0,q8_0-q4_0`, CPU part `GGML_NATIVE=OFF` with AVX2/FMA/F16C/BMI2 (as T53 amendment A1) |
| This branch | the VM checks out the commit of this plan for `results/2026-12-19_realkv_large/sources.json` (revisions and sha256 of every shard); the job file is `scripts/colab/job_realkv_large.py`, the analysis `scripts/analyze_realkv_large.py` |
| HF stack for V2 | `transformers==5.14.1` (as T53's kernels), the `tenzo.kv` of the T53 commit |
| Device | Colab **A100-SXM4-40GB**, asserted at setup (`EXPECT_GPU`). If an A100 cannot be allocated within about 3 hours of retries, nothing is scored on another GPU type |

## 2. Models (all dense; revisions and shard hashes are in `sources.json`, read from the public Hub API on 20 Dec 2026)

| Order | Name in files | Repo (revision) | Licence, gated | Q8_0 weights | KV bytes/token `f16/f16` | Corpus |
|---|---|---|---|---|---|---|
| 1a | `qwen2.5-14b` | `Qwen/Qwen2.5-14B` (`97e1e763…`) | apache-2.0, no | about 15.7 GB | 196 608 | FLORES-32 EN/UK |
| 1b | `qwen2.5-32b` | `Qwen/Qwen2.5-32B` (`1818d358…`) | apache-2.0, no | about 34.8 GB | 262 144 | FLORES-32 EN/UK |
| 2a | `gemma-2-27b-it` | `unsloth/gemma-2-27b-it` (`c3d7bab1…`), a mirror of `google/gemma-2-27b-it` (`aaf20e6b…`, gated=manual) | gemma, mirror not gated | about 28.9 GB | 376 832 | flores11 EN/BG (primary), FLORES-32 EN/UK (descriptive) |
| 2b | `bggpt-gemma-2-27b-it-v1.0` | `INSAIT-Institute/BgGPT-Gemma-2-27B-IT-v1.0` (`2ce5574f…`) | gemma, no | about 28.9 GB | 376 832 | the same two corpora |
| 3 | `qwen2.5-7b` (anchor, optional, last) | `Qwen/Qwen2.5-7B` (`d1497293…`, the revision of T53) | apache-2.0, no | about 8.1 GB | 57 344 | FLORES-32 EN/UK |

- **Variant.** T53's Qwen2.5 runs are the **base** models (`Qwen/Qwen2.5-1.5B`, `Qwen/Qwen2.5-7B`, `results/2026-12-19_realkv/meta.json`), so the
  14B and 32B are the base models too. Gemma-2-27B is `-it`, as the 9B of T53 is `-it`.
- **Gemma mirror.** At plan time the 12 safetensors shards of `unsloth/gemma-2-27b-it` have the same lfs sha256 as the 12 of `google/gemma-2-27b-it`
  (`sources.json`, `gemma_mirror_check`); the VM recomputes sha256 of every shard it downloads and the job stops on any difference. `tokenizer.json`
  (`3f289bc0…`) and `tokenizer.model` (`61a7b147…`) are byte-identical in the official repo, the mirror and BgGPT-27B, and `tokenizer.json` is also the one
  of the 9B family of T53, so T53's committed Gemma ids are reused; V1 checks them against every GGUF.
- **BgGPT-27B** exists, is not gated, has `tokenizer.model`, `base_model: google/gemma-2-27b-it`; the survey has no MamayLM on Gemma-2-27B, so there is **no UK pair** in C5.
- **Not run: Gemma-3-27B-IT.** The owner's condition for it is "only if budget remains"; the budget of C5 was not in the part of the instruction that
  reached me (section 9), so the condition cannot be evaluated and the model is not run without the owner's word.
- **Survey (`agent2/2026-12-19-survey`, `SURVEY_REPORT.md`, job files) was read for duplicates:** it covers Qwen3-8B-Base, Llama-3.1-8B, Mistral-7B-v0.3,
  OLMo-2-7B, EuroLLM-9B, Spectra TriLM/FloatLM, Gemma-3-12B-IT, MamayLM-Gemma-3-12B, Lapa; no 14B, 27B or 32B model. Nothing here duplicates it.
- **No model is partly offloaded.** `n_gpu_layers=999`; the log must say `offloaded N/N layers`; a model that does not fully fit on the 40 GB is **skipped and
  recorded** (the 32B is the tight one: about 34.8 GB of weights plus KV, logits and compute buffers).

## 3. Data

As T53 §3, same windows, same ids files (committed; read from the T53 checkout on the VM): Qwen uses `results/2026-11-24_agent2/H3/flores_qwen_{en,uk}.ids`
(FLORES-32, 32 windows, BOS 151643); the Gemma family uses `results/2026-12-19_realkv/ids/flores11_gemma-it_{en,bg}.ids` (48 windows, ≤ 1023 scored
tokens, BOS 2) and `flores32_gemma-it_{en,uk}.ids`. The raw window texts (needed only by V1) are uploaded from the local copy
`~/tenzo-refs/datasets/flores200/{windows_flores_texts,flores11_texts}.json` with `colab upload` and are never committed.

## 4. KV grid, scorer, statistics

The seven configurations of T53 §4 (`f16/f16`, `q8_0/q8_0`, `q4_0/q4_0`, `q4_0/f16`, `f16/q4_0`, `q4_0/q8_0`, `q8_0/q4_0`), flash attention explicitly enabled for
all, the scorer of T53 §1 (no changes), Q8_0 weights converted by `convert_hf_to_gguf.py` of the pinned llama.cpp commit straight from the pinned safetensors,
4 CPU threads, `n_ubatch = n_ctx`. Statistics: T53 §5 unchanged (pooled, 10 000 paired bootstrap resamples of window indices, seed 0, a fresh generator per
corpus, 95% percentile intervals), computed by `scripts/analyze_realkv_large.py`, a **copy** of T53's `scripts/analyze_realkv.py` in which only `KV_ELEMS`, `PAIRS`
and the text of `plan` differ (the diff is in the header of the file). Identity test, done before this plan was committed: on T53's committed scores the copy
writes a `table_realkv.csv` that is byte-identical to T53's and a `verdict.json` identical apart from the `plan` string.

## 5. Rules

**P1–P5 are those of T53 `PLAN.md` §6 at the pinned commit, verbatim, with the same thresholds** (P1: CI of R inside [−0.2, +0.2] pp; P2: lower CI bound of R > 0;
P3: ΔR = R(`f16/q4_0`) − R(`q4_0/f16`); P4: ΔR = R(`q8_0/q4_0`) − R(`q4_0/q8_0`); P5: manipulation condition κ(base) − κ(adapted) with CI > 0, then
Δ ratio_lt4 on `q4_0/q4_0`). Three outcomes confirmed / refuted / inconclusive (`undefined`, `manipulation_failed` as in T53). No multiplicity correction.
Verdicts are **per model** and only within one device.

- **Qwen2.5-14B, 32B (and the anchor 7B):** P1–P4 on FLORES-32, language UK (the primary set of T53). P5 does not apply.
- **Gemma-2-27B-IT and BgGPT-27B:** P1–P4 on flores11, language **BG**, is the primary set; the same rules on FLORES-32 UK are computed by the same script and
  are **descriptive** (labelled, not counted). **P5 is evaluated for BG only** (`gemma-2-27b-it` against `bggpt-gemma-2-27b-it-v1.0`, flores11, `q4_0/q4_0`).
- **Descriptive size table (no verdict, device-labelled):** relative NLL loss in EN and the other language for `q4_0/f16` (K only), `f16/q4_0` (V only), `q4_0/q4_0`
  for Qwen2.5 1.5B and 7B (T53, T4 CUDA and CPU) and 14B and 32B (A100), and the optional 7B anchor on the same A100 build. This answers "does the collapse
  hold with size" only descriptively; a statement about a trend with size is not made from different devices.
- Not run: the numerical replicate of T53 (F16 weights), V3 (determinism), the exploratory types (`q5_1`, `iq4_nl`), Q4_K_M weights.

## 6. Validation

- **V1 (every GGUF, mandatory).** T53's `realkv_v1_tokens.py` on every corpus of the model: ids detokenized with the GGUF vocabulary equal the HF decoding of the same
  ids; `n_vocab` equals the HF `lm_head` rows (152 064 for Qwen2.5-7B/14B/32B, 256 000 for Gemma-2-27B). A failure of (a) stops the model, and its numbers are not reported.
- **V4 (A100 against CPU).** For every model: CUDA `f16/f16` against the CPU path of the same binary (`CUDA_VISIBLE_DEVICES` empty, `n_gpu_layers=0`), windows 0–1
  of the first corpus, pooled ratio per language in [0.99, 1.01] (T53 §7); the CPU leg is cut at 25 minutes (then "V4 not completed" is recorded). The log must
  show all layers on the GPU and `flash_attn = enabled`. A failed or incomplete V4 is reported and the rows of the model carry the label; the A100 numbers are not
  claimed to equal CPU numbers beyond the measured difference.
- **V2 (base against HF), the reference being of the same type as T53's for the Gemma models: the `tenzo.kv` `fp` scheme in the `legacy` regime (bf16 weights),
  pooled NLL ratio llama.cpp CUDA `f16/f16` over HF in [0.99, 1.01] per language** (T53 amendment A2). Notes on how it is run:
  - The instruction mentioned a bf16 reference with `device_map="auto"` offload. At the T53 commit `HFRunner` **refuses** layers on cpu or disk when the device is CUDA
    (an assertion in `runners.py`), and with `--device cpu --device-map auto` the dtype resolves differently and the `legacy` linear patch under accelerate hooks is
    untested; neither is used. Instead: **14B and the 7B anchor** (bf16 weights, 29.5 and 15.2 GB) run on the A100 itself, 4 windows (0–3); **32B and the 27B models**
    (65.5 and 54.5 GB) run on the VM's CPU, 2 windows (0–1), after the grid, with a limit of 40 minutes per HF run (then "V2 not run (time)"). If `free -g` shows less
    available memory than the weights plus 8 GiB, "V2 not run (memory)".
  - **Qwen:** both references are run, as T53 did for Qwen2.5-7B: the planned `legacy`, and the diagnostic `legacy32` (weights bf16, activations fp32; T53 amendment A4).
    **Status rule (T53 A4, fixed before the data):** the status of a model is the outcome of `legacy`; `legacy32` is recorded next to it as `a4_diagnostic`. If `legacy`
    fails and `legacy32` passes, the rows are labelled "V2 failed, A4 diagnostic passed" and **whether they count as results is the owner's decision**; the numbers are
    shown either way, never hidden. This is written down knowing that for Qwen2.5-7B T53 observed `legacy` 0.954 / 0.963 (failed) and `legacy32` 1.000 / 1.0008 (passed); a
    repeat for 14B and 32B is possible and is not assumed.
  - **Gemma-2-27B-IT and BgGPT-27B:** `legacy` only, on flores11 EN/BG windows 0–1. The FLORES-32 EN/UK rows of these two models have "V2 not run" (they are descriptive anyway).
  - A model whose V2 did not pass, or was not run, has its rows labelled `V2 failed` / `V2 not run` in every table; they are not counted among confirmations or refutations
    (T53 §7: no llama.cpp number is reported as a result without a passed V2).

## 7. Where and how the work runs

One Colab A100 VM for the whole task, so that the build is done once; no VM idle: the next model is downloaded while the previous one is scored when the disk allows.
Per model, in the VM job: download of the pinned revision (no token, nothing from a gated repo) → sha256 of every shard against `sources.json` → conversion to Q8_0 →
tensor audit (`GGUFReader`, as T53) → V1 → V4 → grid (one corpus after the other) → delete the GGUF → V2 → delete the HF weights ("bf16 on the VM is deleted at once after its
last use": the HF reference is the last use, so right after V2). The result directory of a model is zipped, downloaded with `colab download` and its sha256 compared **after every
model**; losing the VM then costs at most the model in progress. Only scores, JSON and trimmed logs enter the repository (no weights, no GGUF, no raw text, nothing over 5 MB).
Disk: the peak of the 32B is about 65.5 GB of safetensors plus about 34.8 GB of GGUF (about 100 GB); `df` is printed at setup and before every download, one model is processed at a time,
and a download is started in advance only if the free space after it stays above the peak of the model being processed plus 20 GB; if the disk is too small for a model, that model is skipped and recorded.
Order: 1a → 1b → (2a and 2b, as a pair) → 3. The laptop does only light work under `nice -n 19`.

## 8. Cost estimate and stop rules (the estimate is NOT measured: no model of C5 has been run; it is built from T53's timings and the sizes)

A100 rate 9.59 units/h (measured earlier this session). Estimated VM time: setup and CUDA build about 0.5 h (T53's `sm_75` build took 34 min on 4 cores; sm_80 has fewer
architectures but the VM has more cores); 14B about 0.45 h; 32B about 1.1 h (download 65.5 GB, conversion, grid, CPU V2 with two regimes); each 27B model about 0.8 h;
the 7B anchor about 0.25 h. Total without the anchor about 3.65 h, **about 35 units**; uncertainty ±50%.

- **Budget of C5: 40 units** (my conservative reading of an instruction that reached me truncated, section 9; the 80-unit session limit stays the ceiling: 32.2 units of
  the session were spent before C5 (balance 598.25 at the start of the session, 566.09 after H6 pl/bg/cs), so 40 keeps a reserve of about 8). Tracked as wall time of the VM × 9.59 (balance readings lag); `colab usage` before and after.
- **Gate before each model:** it is started only if (units spent in C5 so far) + 1.3 × (its estimate) ≤ 40. The pair is started only if **both** models fit under that rule
  (a pair with one member is not informative for P5). The anchor is last and only under the same rule.
- **Stop rule:** a model whose own time exceeds 2× its estimate is stopped and recorded as incomplete; at 40 units the VM is stopped. No analysis of incomplete sets.
- The balance of the stop: `colab sessions` empty at the end; the VM is stopped as soon as the last needed model is downloaded.

## 9. Order of events and the truncated instruction

- Before this plan: T53's plan and report, the survey's report and job files, and the Hub metadata were read; the T53 results (collapse on Qwen2.5-1.5B/7B, near zero on
  Gemma) and the V2 history of Qwen2.5-7B are known to me, so the choices above (both V2 regimes for Qwen, the `legacy` reference for the Gemma models) were made with
  that knowledge. **No score of any model of C5 exists**; no smoke run that produces scores was done before this plan (a tiny-model check of the job script, if made after
  this commit, is infrastructure and is not kept).
- **The owner's message was cut off in the middle of a sentence:** its last words are "…bf16 на ВМ видаляєш одразу після" (the weights of the HF checkpoint on the VM are deleted
  right after …). Everything after that point did not reach me, including, if it was there, the C5 budget. I did not reconstruct it: the weights rule is read as in section 7,
  the budget is the conservative cap of section 8, and Gemma-3-27B is not run. These are questions to the owner in the report.

## 10. Reporting

`results/2026-12-19_realkv_large/`: this plan, `sources.json`, `scores/<corpus>/<model>.cuda-a100.q8_0/<k>_<v>_<lang>.txt`, `meta.json` and `validation/` per model, `build_meta.json`,
`verdict.json`, `table_realkv.csv` (from `scripts/analyze_realkv_large.py`), `REALKV_LARGE_REPORT.md`, and the section in `COLAB_REPORT.md` (units before/after, decision log).
**Not claimed:** any number of a model whose V1 failed; any verdict outside these rules, on incomplete data or from per-window comparisons; a trend with size that mixes devices
or uses a model that was skipped; "q4_0 harms Ukrainian/Bulgarian" when the CI of R contains 0; competence as a cause outside a pair with an identical tokenizer; CUDA numbers equal to
CPU ones beyond the measured V4 difference; anything about tasks; anything about a model that was not run (Gemma-3-27B) or was skipped for not fitting.
