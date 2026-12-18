# Plan: `tenzo.kv` (2026-12-18)

Sections K2 and K3 are committed before any run. Later sections (K5) are appended and committed before the runs they govern.

## Plan (K2: regression)

**Reference code:** `tools/reference/kv_ptq.py`, `scripts/kv_eval_lib.py`, `scripts/run_h3_flores.py` at `0ae487c`. None of them is edited.

**Compute regimes.** The old HF runners are not "fp32 compute". Weights are bf16, each `Linear` runs in fp32 and its output is cast **back to bf16**, so hidden states, RMSNorm, RoPE, Q/K/V and the attention matmuls are bf16. Only softmax and log-softmax are fp32. The package names two regimes:

- `legacy`: the behaviour above. Default on CPU and the only regime compared with committed score files.
- `fp32`: weights and every activation in fp32. Used for GPU (T4 has no bf16) and for GPU↔CPU parity.

**Checks and pass rules.** Threads as in the old runs: 4 for BitNet, 6 for HF models.

| # | Check | Pass rule |
|---|---|---|
| R1 | `tools/reference/test_kv_ptq_head_dim.py` | `RESULT: PASS` |
| R2 | `tenzo.kv.schemes` against `kv_ptq@0ae487c`: all schemes and windowed variants, head dim 64 and 128, T in {7, 64, 100}, seeded random K/V, CPU fp32 | `torch.equal` on every output tensor, same dtype; identical `bits()` |
| R3 | Golden BitNet through `tenzo.kv`, `S3+s4r32`, FLORES-32 windows 0–3, EN and UK | header, `w` and `lp` lines byte-identical to the first 9 lines of `results/2026-11-24_agent2/H3/scores/bitnet/S3_s4r32_{en,uk}.txt` |
| R4 | EuroLLM-1.7B through `HFRunner` (`legacy`, CPU), windows 0–3, EN and UK, `fp`, `tenzo_int8`, `S3+s4r32`, against `results/2026-11-24_agent2/H3/scores/eurollm/` | token counts equal, and either `w`/`lp` lines byte-identical, or every window has \|ΔNLL\| ≤ 1e-4 nat and the 4-window pooled NLL ratio new/old is in [0.99999, 1.00001] |
| R5 | B=1 full forward against layer-major scoring in `HFRunner`, `fp` and `S3+s4r32`, windows EN 0 and UK 0 | max \|Δlp\| < 1e-5 |

**Control for R4.** The old `run_h3_flores.py` HF path is run on the same 4 windows in the current environment (copy of the script in a scratch tree, so no committed score file can be overwritten). If the old code does not reproduce the committed bytes here, byte identity is unreachable for environmental reasons and R4 is judged by the tolerance rule. If it does reproduce them, a non-identical `HFRunner` result is treated as a difference in my code and examined before the tolerance rule is applied.

**Stop rule.** If any of R1–R5 fails, no new experiment is run and the report states why.

**Amendment to K2, committed after the control run and before any run of `HFRunner` on a real model.**

- The committed HF score files were produced by the system Python (torch 2.11.0+cpu, transformers 4.57.6), not by `.venv` (torch 2.13.0, transformers 5.14.1). The old `run_h3_flores.py` does not start under `.venv`: `create_causal_mask` renamed `input_embeds` to `inputs_embeds`.
- In the system environment the old code reproduces the committed EuroLLM windows 0–3 byte for byte (all six files).
- R4 and R5 are therefore run twice, in both environments, with the pass rules unchanged. In the system environment (package on `PYTHONPATH`, nothing installed) a non-identical result counts as a difference in my code and is examined first. The `.venv` run is the check of the installed package.

## Plan (K3: GPU↔CPU parity smoke)

- Model `Qwen/Qwen2.5-0.5B`, FLORES-32 windows 0–3, EN and UK, schemes `fp` and `S3+s4r32`.
- Regime `fp32` on both sides: laptop CPU against Kaggle T4 (one GPU). TF32 and autocast off.
- **Baseline rule (`fp`):** every window \|ΔNLL_GPU − ΔNLL_CPU\|, that is \|NLL_GPU − NLL_CPU\|, ≤ 1e-3 nat.
- **Quantized rule (`S3+s4r32`):** every window \|NLL_GPU − NLL_CPU\| ≤ 0.05 nat, and for each language the pooled rel (ΣΔ/ΣB over the 4 windows) differs by ≤ 0.02 percentage points. The wider bound is because ternary thresholds and rounding can flip on 1-ulp differences between devices.
- **Outcomes, fixed now:**
  - Both pass: GPU runs may proceed. GPU numbers are reported as matching CPU only within the measured differences.
  - Baseline passes, quantized fails: H5 and H4b may still run, because every arm of each comparison runs on the same device type and regime. The report states that GPU quantized numbers are not interchangeable with CPU ones, with the measured differences.
  - Baseline fails: stop. No H5/H4b/H6 runs until the cause is found.

---

# K5: pre-registration of new experiments

Committed before any score of these models or of Belebele exists (this includes the K3 smoke, which scores Qwen2.5-0.5B on FLORES windows 0–3).

## Common to H5, H4b, H6

- **Code:** `tenzo.kv` at the commit recorded in each run's `meta.json`. Regime `fp32` for every model (T4 for models up to 3B, A100 for 7B in Colab), TF32 off. No score file from the committed `legacy` runs is mixed into a new comparison, except the EuroLLM reference interval that the H4 rule names.
- **Statistics:** 10,000 paired bootstrap resamples, seed 0 (a fresh generator per corpus), 95% percentile intervals; `rel` pooled (ΣΔ/ΣB).
- **Primary scheme:** `S3+s4r32`. `tenzo_int8` and `S3V4+s4r32` are reported next to it and carry no verdict.
- **Scripts:** verdicts of H5 and H4b come from `scripts/analyze_kvlib_h5_h4b.py`, committed with this plan; it imports the committed analysis scripts without editing them. New runs use new model keys (`qwen2.5-0.5b`, `-1.5b`, `-3b`, `-7b`, `olmo-2-1b`, `olmo-2-7b`) in `results/2026-12-18_kvlib/{h5,h4b}/scores/`, never the legacy `qwen` key. A verdict is produced only from complete sets of 32 windows.
- **Parity checks in `fp32`:** only base-vs-HF-eager and LM-head-vs-model are checks; for quantized schemes both sides of the B=1 comparison are the same code path, so it proves nothing.
- **Metrics (H5, H4b):** `R` (pp) = rel_UK − rel_EN; `κ_UK` = B_UK/B_EN (base NLL totals); `φ_UK` = N_UK/N_EN; `ratio_lt4` = matched-difficulty UK/EN damage ratio on tokens with base NLL < 4 (`analyze_matched_difficulty.py`, called through a wrapper that only replaces `SETS`); Kitagawa decomposition (`analyze_disparity_decomposition.py`, same way).
- **Undefined ratio:** `ratio_lt4` exists only if the EN matched damage has a 95% interval above 0. If a model a verdict needs lacks it, that verdict is `inconclusive`.
- **Data:** FLORES-32 EN/UK, the 32 windows of H3 (ctx budget 1024, no truncation).

## Plan (H5: competence within one tokenizer family)

- **Models:** `Qwen/Qwen2.5-0.5B`, `-1.5B`, `-3B` (Kaggle T4); `-7B` (Colab A100, run by the owner). The four share one `tokenizer.json` (same git blob on the Hub), so all use the committed `flores_qwen_{en,uk}.ids` and `φ_UK` is constant by construction.
- **Known confound:** 0.5B has head_dim 64; 1.5B, 3B and 7B have 128. Size therefore changes the rotation size and scale overhead at the first step.
- **Primary verdict** (on 0.5B, 1.5B, 3B; `S3+s4r32`), with conditions:
  - (a) `κ_UK` decreases strictly: 0.5B > 1.5B > 3B, and κ(0.5B) − κ(3B) has an interval above 0;
  - (b) `ratio_lt4`(0.5B) − `ratio_lt4`(3B) has an interval above 0;
  - (c) `ratio_lt4`(1.5B) − `ratio_lt4`(3B) > 0 as a point estimate (both head_dim 128).
- **Verdicts, in this order:**
  1. `manipulation_failed`: (a) does not hold (size did not reduce κ, so the question is not tested);
  2. `competence_within_tokenizer`: (a), (b) and (c) hold;
  3. `confounded_with_head_dim`: (a) and (b) hold, (c) does not;
  4. `competence_not_supported`: (a) holds and the interval of the difference in (b) lies entirely below 0;
  5. `inconclusive`: otherwise.
- **Reported next to the verdict, with no rule:** `diff_vs_en` (matched UK − EN damage, b < 4) per size and its small-minus-large contrast; `rel` EN and UK of `S3+s4r32` and `tenzo_int8` per size.
- **7B:** when its scores exist, the same rule is evaluated again with 7B as the largest model (0.5B > 1.5B > 3B > 7B; (b) 0.5B − 7B; (c) 1.5B − 7B) and reported next to the primary verdict, not instead of it. 7B runs on another GPU type; this is stated with the result.
- **Qwen caveat, reported with every H5 table:** Qwen2.5 has bias in Q/K/V and large outlier K dimensions. In the committed legacy run at 1.5B, `S3+s4r32` costs rel **+22.7% EN** and +54.3% UK (EN matched damage about 0.84 nat/token). Damage that large and language-independent pulls `ratio_lt4` toward 1 at every size, so (b) can fail, or verdict 4 fire, for reasons unrelated to competence. The INT8 penalty alone is about +1.6% EN, +4.1% UK.

## Plan (H4b: English-centric full-precision control)

- **Models:** `allenai/OLMo-2-0425-1B` (Kaggle T4); `allenai/OLMo-2-1124-7B` (Colab A100, owner). Both non-gated.
- **Data:** FLORES-32 EN/UK tokenized with the model's `tokenizer.json`; BOS = 100257 (`<|endoftext|>`, the tokenizer's `bos_token`; the config has no `bos_token_id`). A window with more than 1023 scored tokens in either language is dropped from both and reported.
- **Verdict per model** (the H4 rule unchanged, `S3+s4r32`, FLORES-32):
  - `not_ternary_specific`: `κ_UK >= 2.5` and `ratio_lt4 >= 3.0` and its interval does not overlap EuroLLM-1.7B's `[1.17, 2.41]`;
  - `ternary_weights`: `κ_UK >= 2.5` and `ratio_lt4 <= 2.0`;
  - `uninformative_control`: `κ_UK < 2.5`;
  - `inconclusive`: otherwise.
- **Regime caveat:** the EuroLLM interval was measured in `legacy`, OLMo in `fp32`. `utter-project/EuroLLM-1.7B` is now gated on the Hub (`gated=auto`), so it is not downloaded anywhere. A sensitivity row in `fp32` is run only from the local copy on the laptop CPU, and only if `MemAvailable >= 10 GB` (MemoryMax 8G); otherwise the skip is recorded. The verdict uses the interval the rule names either way.

## Plan (H6: Belebele, downstream)

- **Data:** `facebook/belebele` (CC-BY-SA-4.0, not gated), `eng_Latn`, `ukr_Cyrl`, `pol_Latn`, `bul_Cyrl`, `ces_Latn`; all 900 questions, aligned across languages by (`link`, `question_number`).
- **Scoring:** context `P: {flores_passage}\nQ: {question}\nA:` preceded by BOS; each of the four answers is scored as the continuation ` {answer}` by teacher forcing. Context and answer are tokenized **separately** and their ids concatenated, so no token crosses the boundary. Choice = highest **mean** log-probability per answer token. One unpadded forward per (question, answer) sequence, the path that the parity checks cover. KV quantization applies to the whole sequence as the scheme defines it: with sinks 4 and recent 32, the question and `A:` lie mostly inside the INT8 recent window, so mainly the passage is quantized. A question whose longest sequence exceeds 1024 tokens in any language is dropped in all and counted. Belebele is loaded from the Hub at run time and its text is not stored in the repository.
- **Schemes:** `fp`, `S3+s4r32` (primary), `S3V4+s4r32`.
- **Models:** `Qwen/Qwen2.5-1.5B`. EuroLLM-1.7B is skipped: gated on the Hub, and 3 600 sequences per language and scheme are not feasible on the laptop CPU. BitNet golden only if time remains.
- **Metric:** accuracy `acc(L, s)`; drop `Δ_L = acc(L, fp) − acc(L, s)`; disparity `G = Δ_UK − Δ_EN` in pp, paired bootstrap over questions (all languages and schemes resampled together).
- **Verdict per model, `S3+s4r32`:**
  - `uninformative_at_chance`: the lower bound of the base accuracy interval is <= 25% in EN or in UK;
  - `disparity_confirmed`: otherwise, `G > 0` with its interval above 0;
  - `reverse`: otherwise, `G < 0` with its interval below 0;
  - `inconclusive`: otherwise.
- `pl`, `bg`, `cs` are descriptive.
- **Smoke:** 20 questions per language on CPU to test the harness; its numbers are not reported as results.

---

# Amendment A1 (after the first K3 smoke, before its rerun and before any H5/H4b/H6 score)

**What happened.** The first smoke (commit `b3bf1cc`) failed both K3 rules: `fp` max window \|ΔNLL\| 0.022 nat (tolerance 1e-3), `S3+s4r32` 13.8 nat (tolerance 0.05) and rel difference 0.27 pp (tolerance 0.02). Evidence: `smoke/parity_t4_cpu.json`, `smoke/diagnose_parity.json`.

**Causes.**
- Baseline: the CPU's fp32 log-softmax over the 151 936-entry vocabulary is biased by about +5e-5 per token. The T4 agrees with the same CPU logits normalised in fp64 (window \|ΔNLL\| <= 3.5e-4).
- Quantized: `S3+s4r32` on Qwen2.5-0.5B is chaotically sensitive. A relative 1e-6 noise on the embeddings, on one CPU, moves a window's NLL by up to 40.6 nat (`fp`: <= 2e-4).

**Change.** In the `fp32` regime only, log-softmax is computed in fp64 (as the golden BitNet reference already does). `legacy` is untouched, so K2 stands. All H5, H4b and H6 runs use the changed code.

**Rerun.** The smoke is repeated on both devices with the K3 tolerances unchanged, and the K3 outcome table applies to the rerun. The first smoke stays on record as failed.

**Numerical replicate (H5, H4b; descriptive, no rule).** Because a quantized window NLL is not stable to 1e-6 noise, each H5 and H4b model is scored a second time (`fp` and `S3+s4r32`) with the input embeddings multiplied by `1 + 1e-6·N(0,1)` (seed 1), in `{h5,h4b}/replicate/`. The analysis script reports the verdict computed on the replicate next to the primary one. The primary verdict uses only the unperturbed run; if the two disagree, the report says so and the verdict is called unstable.

---

# Amendment A2 (before any H6 score)

The K3 outcome "baseline passes, quantized fails" names H5 and H4b but not H6; this was an omission. H6 has the same structure (every arm of every comparison runs on the same T4 type in the same regime), so it proceeds under the same condition, and its GPU numbers are not claimed to reproduce on another device. No replicate is run for H6: chaotic flips of single answers are part of the question-level variance that the bootstrap resamples.

---

# Amendment A3 (H6 on Qwen2.5-7B; committed before any H6 score of this model)

**Order of events, stated so the amendment can be judged.** (1) The H5/H4b runs of Qwen2.5-7B and OLMo-2-1124-7B on FLORES-32 (C1, commits after `88de7de`) were already scored and analysed when A3 was written; they show how `S3+s4r32` behaves on this model, and A3 was not shaped by them (the languages, schemes and the rule below follow the owner's instruction and the unchanged H6 rule). (2) The only H6 run of this model before A3 is a **20-question cost probe**; its accuracies were scrubbed from the output (`kvlib_h6_belebele.py` prints them, the job script removes them) and are not used for anything. Its timing is in `h6/probe_qwen2.5-7b/timing.txt`.

**Model, regime, device.** `Qwen/Qwen2.5-7B`, regime `fp32` (weights and activations fp32, log-softmax fp64, TF32 off), Colab **A100-SXM4-40GB** (the same device as the 7B runs of H5/H4b). Code: `tenzo.kv` and `scripts/kvlib_h6_belebele.py` at `96ac7565b2005e7ccac67efd6de928f50328fe6a` (neither file differs between that commit and `cc5530a`, the commit of the 1.5B run). All 900 questions, none dropped except by the 1 024-token rule of K5 (decided from all five languages, as before). No replicate (A2).

**Languages and schemes.**
- Scored: `en`, `uk`; schemes `fp`, `S3+s4r32` (primary), `S3V4+s4r32` (descriptive, no verdict), in this order, so the registered comparison is complete first.
- **Not scored: `pl`, `bg`, `cs`.** They are descriptive and the full set would exceed the 15-unit budget set for this run (about 20 more units; not measured for these languages, which have their own token lengths). They can be added by a later amendment committed before their scores.

**Verdict rule: unchanged** from K5 (`S3+s4r32`, paired bootstrap over questions, 10 000 resamples, seed 0): `uninformative_at_chance` if the lower bound of the base accuracy interval is <= 25% in EN or in UK; else `disparity_confirmed` if `G = Δ_UK − Δ_EN > 0` with its interval above 0; else `reverse` if `G < 0` with its interval below 0; else `inconclusive`. Nothing may be said about H6 on 7B if either base lower bound is <= 25%.

**Measured cost (20-question probe, same device, same code).** Steady-state seconds per 20 questions (80 sequences): EN 11 (`fp`) and 12 (`S3+s4r32`); UK 23 (`fp`) and 24 (`S3+s4r32`); the two language orders agree within 1 s. For 900 questions (x45): EN 495 s and 540 s, UK 1 035 s and 1 080 s, so the registered part (`fp`, `S3+s4r32`, EN and UK) takes about 3 150 s, and with `S3V4+s4r32` (assumed to cost like `S3+s4r32`) about 4 770 s, plus about 100 s of loading. At the measured rate of 9.59 units/h on this device: **about 8.7 units for the registered part and about 13 units with `S3V4+s4r32`**. The first 20 questions may not be representative of the length of all 900, so the uncertainty is put at +-30%.

**Stop rule.** If the run exceeds twice the estimate (about 26 units, or 2.7 h), it is stopped and what exists is reported as incomplete; no verdict from incomplete sets.


# Amendment A3-b (H6 on Qwen2.5-7B: Polish, Bulgarian, Czech, descriptive; committed before any score of these languages for this model)

**Order of events, stated so the amendment can be judged.** (1) The en/uk part of H6 on this model (A3) is finished: scores, `verdict.json` (``disparity_confirmed``) and the report were committed (`e8798e1`, `d910b29`) before this amendment, so the owner's decision to add pl/bg/cs was taken after the en/uk result was known. (2) The only pl/bg/cs run of this model before A3-b is a **20-question cost probe**; its accuracies were scrubbed from the output (the job script removes them, and no result file of the probe was copied to the repository or looked at). Its timing is in `h6/probe_qwen2.5-7b/timing_pl_bg_cs.txt`. (3) Nothing else of pl/bg/cs on this model exists.

**Decision of the owner (18-19 Dec, this session):** add `pl`, `bg`, `cs` to H6 on Qwen2.5-7B, **descriptively**. The H6 verdict rule (en/uk, `S3+s4r32`) is **unchanged** and does not depend on these languages: the verdict of `verdict.json` for en/uk must come out identical after they are added (checked and reported).

**Model, regime, device.** As A3: `Qwen/Qwen2.5-7B`, regime `fp32` (weights and activations fp32, log-softmax fp64, TF32 off), Colab **A100-SXM4-40GB**, code of `tenzo.kv` and `scripts/kvlib_h6_belebele.py` at `96ac7565b2005e7ccac67efd6de928f50328fe6a`, all 900 questions, none dropped except by the 1 024-token rule of K5 (decided from all five languages, so the question set is the same as in A3), no replicate (A2). If an A100-SXM4-40GB cannot be allocated within about 3 hours of retries, the run is **not** moved to another GPU type and nothing is scored.

**Languages and schemes.**
- Scored: `pl`, `bg`, `cs`; schemes `fp`, `S3+s4r32`, in this order (all schemes of one language set are scored on the same GPU, as required).
- `S3V4+s4r32` (descriptive): **not scored** for pl, bg, cs (see the rule below and the measured cost: the gate evaluates to 31.9 > 25). It stays in the en/uk files of A3 only. The rule was fixed from the probe numbers before the full run: S3V4 is scored only if (units spent in this task up to the start of the full run) + 1.3 x (estimate for `fp` and `S3+s4r32`) + 1.3 x (estimate for `S3V4+s4r32`) <= 25 units; S3V4 is never started and then cut by the budget (a truncated language would leave unequal sets).
- The en/uk scores of A3 are reused as they are (same device, same code, same questions); they are not recomputed. The `G` of pl/bg/cs is `Δ_L − Δ_EN` against the EN scores of A3.

**Status of the result: descriptive.** For pl, bg, cs the output is accuracy per scheme with its interval, the drop `fp − scheme` and `G = Δ_L − Δ_EN` as printed by `kvlib_h6_belebele.py analyze`, each with a 95% percentile interval of the same paired bootstrap (10 000 resamples, seed 0, over questions). **No verdict is formed for pl, bg or cs.** For any language whose `fp` accuracy has a lower interval bound <= 25% nothing is claimed beyond "at chance".

**Post-hoc analysis (labelled so in the file and in the report).** After the scores, the already committed `scripts/kvlib_h6_exploratory.py` (share of the headroom over chance lost, `(acc_fp − acc_s)/(acc_fp − 0.25)`, paired bootstrap, 10 000 resamples, seed 0) is run on all five languages. It was defined after the H6 scores of the 1.5B model were seen and decides nothing. Because `S3V4+s4r32` is not scored for pl/bg/cs, that script (which opens every scheme x language TSV) gets a minimal edit in a separate commit before it is run on this model: a (scheme, language) pair without a TSV is skipped; the formulas are not changed.

**Measured cost (20-question probe, A100-SXM4-40GB, same code, `pl,bg,cs` order).** Steady-state seconds per 20 questions (80 sequences), from differences of consecutive cell times (`h6/probe_qwen2.5-7b/timing_pl_bg_cs.txt`): `bg` 21 (`fp`) and 22 (`S3+s4r32`); `cs` 19 and 21; `pl` 19 (`S3+s4r32`; `fp` of `pl` is the first cell of the process, which includes loading, so it is taken equal to `S3+s4r32`, as in en/uk where `fp` was 1 s below). For 900 questions (x45): `fp` pl 855 s (assumed), bg 945 s, cs 855 s = 2 655 s; `S3+s4r32` pl 855 s, bg 990 s, cs 945 s = 2 790 s; plus about 100 s of loading: about 5 550 s = 1.54 h; at 9.59 units/h on this device **about 14.8 units** for `fp` and `S3+s4r32` (+-30%: 10.4 to 19.2). `S3V4+s4r32` (assumed to cost like `S3+s4r32`) would add 2 790 s, about 7.4 units. **Gate:** units spent before the full run (the VM is up since about 22:56 UTC; at most 3 are allowed for) + 1.3 x 14.8 + 1.3 x 7.4 = 3 + 19.2 + 9.7 = 31.9 > 25, so `S3V4+s4r32` is not scored; without it 3 + 19.2 = 22.2 <= 25, so the registered part goes ahead (the estimate itself, 3 + 14.8 = 17.8, is below 25).

**Stop rule.** The run is stopped, and what exists is reported as incomplete, as soon as either (a) it exceeds twice the estimate, or (b) the units spent in this task exceed **25** (the budget of the owner; tracked as wall time x 9.59 units/h, because balance readings lag), whichever comes first. No analysis of incomplete sets.

**Software note.** On the probe's meta file (it holds no accuracy) the Belebele revision (`c8e56b6fb6e58e7000e648ffb8828375ac7c059b`), the model revision (`d149729398750b98c0af14eb82c78cfe92750796`), torch (`2.14.1+cu130`), transformers (`5.14.1`), CUDA 13.0, TF32 off and the GPU are the same as in the en/uk run of A3 (`meta_en_uk.json`); the revisions are read live from the Hub by the script, so the same fields of the meta file of the full run are compared again after the run and any difference is reported. `analyze` asserts that the metas have the same question set, dropped set and dataset revision.
