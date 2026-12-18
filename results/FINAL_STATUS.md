# Tenzo KV-Quantization Disparity — Final Status & Handover (`2026-12-17`)

- **Branch / Tree:** `agent2/2026-12-17` (branched from `agent2/2026-11-26@6a1ef22`; base weights `models/bitnet-1.58b/weights.bin` unchanged, `sha256 68c8f32b7f5d905ed7b3aaaf688e8913ed12227c7d9afc1bf3f429e3479400d1`).
- **Draft Manuscript:** `paper/draft_v1.md` (stitched from `intro_draft`, `method_draft`, `results_draft`, `discussion_draft`); Tables: `results/paper/tables.{md,tex}` (`Tables 1–8`); Claims Registry: `results/paper/claims.md`.

---

## 1. Main Findings (with `claims.md` IDs & Verification Status)

| Theme | Finding & Key Quantitative Result | Claim ID(s) | Status |
|---|---|---|---|
| **Baseline INT8 KV** | Near-lossless across BitNet (`EN ×1.004`, `UK ×1.002`), EuroLLM, and SmolLM2 (`FLORES-32 R = +0.04 [-0.02, +0.09] pp`); Qwen2.5 shows small INT8 penalty (`×1.016 / ×1.041`). | `T10-01`, `T30-r3-qwen`, `2026-11-24-H3`, `2026-12-17-H4` | `verified` / `agent-only` |
| **Parallel Disparity (`S3+s4r32`)** | ~2.9-bit rotated ternary KV hurts UK & non-EN more than EN on identical content across models and corpora (`FLORES-32 R = +1.22` BitNet, `+0.47` EuroLLM, `+31.56` Qwen pp; `NTREX-24 R = +1.51` BitNet, `+1.38` EuroLLM pp). UTF-8 `BPB` hides EuroLLM's gap due to `1.82×` byte/char ratio. | `2026-11-24-H3`, `2026-11-24-b-H4`, `2026-11-23-L3` | `verified-by-coordinator` / `agent-only` |
| **Mechanism Ablations** | **V** drives `90.3%` of `D` vs `39.0%` for **K** (`FLORES-12`), concentrated in early (`47.2%`) and late (`35.9%`) layers; `r=128` cuts `82.6%`. Rel-L2 error and far attention mass match across EN/UK. | `2026-11-24-H4` | `verified-by-coordinator` |
| **Character Window & T51 V-Bits Pareto** | Character window `S3+s4c120` cuts `R` by `22%` on BitNet FLORES-32 and `71%` on EuroLLM UK (`+0.56 -> +0.16 pp`). At identical `4.039` effective bits (`4.058 @512`), `S3V4` cuts `R` by `60%` vs `S13` (`+0.50` vs `+1.23 pp`, paired `−0.737 pp`, `P<=0=0`), proving bits belong in V. At `≤ 3.5` bits, `S3 C240` (`3.159b`, `R=+0.35 pp`) beats V-bits; iso-loss `char_C` beats `v_bits`. | `2026-11-24-b-H1`, `2026-11-24-b-H3b`, `2026-12-17-H3` (`2026-11-25-coord-ISO`: `exploratory`) | `verified` / `agent-only` + `exploratory` |
| **Fertility vs Competence (11 Langs, `+ fi`)** | **Fertility ($\varphi_L$) multiplies damaged tokens; competence ($\kappa_L$) sets damage per token.** Across all `10` non-EN FLORES-200 langs, `ratio_lt4` yields **`competence`** in **both** BitNet (`β_logκ = +0.97`) and EuroLLM (`β_logκ = +0.54 [+0.09, +0.80]`); `excess` yields **`both`** in BitNet (`β_logφ = +0.41`, `β_logκ = +0.63`) and `competence` in EuroLLM. `R` divides by `B_L = κ_L·B_EN` (`R_L = excess_L/(κ_L·b̄_EN) + rel_EN(1/κ_L−1)`, `<5e-16 pp` err). | `2026-12-17-H2-fi`, `2026-11-25-coord-MD`; `DEC` & `EXC` | `agent-only` / `verified-by-coordinator` (`DEC`, `EXC`: `exploratory`) |
| **H4 Control (`SmolLM2-1.7B`)** | On `FLORES-32` (`ctx=1024`, `B=1` parity `0`), `φ_UK = 3.921`, **`κ_UK = 2.224 [2.146, 2.301] < 2.5`** ⇒ pre-registered verdict **`uninformative_control`**. Descriptive `R = +7.63 pp`, `ratio_lt4 = 3.63× [3.01, 4.52]` (between EuroLLM `1.60×` and BitNet `7.49×`). | `2026-12-17-H4` | `agent-only` |
| **Context Length & Calibration** | `ctx=2048` positional drift tracks multi-document concatenation (`EN-concat`), not language. Mixed EN+UK `α` calibration transfers OOD (`95% CI > 1`). | `2026-11-24-H1b`, `2026-11-23-H1-sim`, `2026-11-24-H2` | `verified-by-coordinator` |
| **C++ Runtime & Speed (`B1`/`B2`)** | Engine `ternary_rot` matches simulator within 95% CI (`ctx=512, 2048`) and passes `G6` + `PPL4` after `public_claims_cpp.patch`. Tenzo `int8_fused` decodes `24.5` vs `14.9 tok/s` for `bitnet.cpp i2_s` (`KV q8_0`, `@pp=128`); batched prefill is at parity (`~51–54 tok/s`); `~1.4×` (`1.39×`: `0.85` vs `1.18 GB/tok`) comes from INT8 vs F16 LM head (`+0.3%` PPL). Laptop build flags verified optimal. | `2026-11-23-H1-eng`, `2026-11-23-H3`, `2026-11-26-B1`, `2026-12-02-coord-B2`, `2026-12-17-B2`, `2026-12-17-CPP` | `verified-by-coordinator` / `agent-only` |
| **ARM Reference Rig (`rpi4`)** | Raspberry Pi 4B (`4 × Cortex-A72`, NEON, no dotprod, `triad 4T = 4.004 GB/s`, `throttled=0x0`): `13/13` planned P1 items `valid` + `T06` `valid` + cross-day retest within `0.23%` + equal-bytes `B2-q8` (`2/2` `valid`). **`B2-ARM` + `B2-q8` verdict:** native NEON `bitnet.cpp` is **`memory-bound`** with both F16 emb (`3.21 tok/s`, `0.95× triad`) and `Q8_0` emb (`0.8716 GB/tok`: `4.40` at 2T / `4.10 tok/s` at 4T, `0.89× triad`; `4.14 tok/s` `pp128` `KV q8_0`, `RSS 923.7 MB`); Tenzo (`0.8516 GB/tok`, untuned AVX2→NEON port) is **`mixed`** (`3.59 tok/s`, `0.76× triad`, `4T/2T=1.47×`, `0.877×` vs `bitnet-q8` `@pp16`, `0.849×` `@pp128`). `P2` disparity ratios match (`1.0375`, `1.1184`, `3/4` PASS, formal `розходиться`). | `2026-12-17-RPI4-{P1,B2,B2Q8,P2,P3,RETEST}` | `agent-only` |

---

## 2. What Cannot Be Claimed
1. **Do not claim "Tenzo kernels are 1.65× faster than bitnet.cpp."** Use only: *"Tenzo decodes at 24.5 tok/s vs 14.9 tok/s in bitnet.cpp with its released `i2_s` model; ~1.4× of this comes from the INT8 LM head (+0.3% PPL); batched prefill is at parity."* (`2026-12-02-coord-B2`, `2026-12-17-B2`).
2. **Do not claim "the cause is tokenization" or "the cause is competence" from `R` alone (no `"R → tokenization"` causal claim).** State: *"Fertility multiplies the number of damaged tokens, while competence determines the damage per token."* (`2026-12-17-H2-fi`, `2026-12-02-coord-EXC`).
3. **Do not over-interpret `H4` (`SmolLM2-1.7B`).** Under the pre-registered threshold `κ_UK ≥ 2.5`, `SmolLM2-1.7B` (`κ_UK = 2.224` on FLORES-32) is formally **`uninformative_control`**; separating ternary weights from weak competence remains open.
4. **Do not generalize** beyond 2–4 models (`1.5B–2B`, 1 ternary-native), 11 European languages (no CJK/Arabic/Indic), post-training KV quantization, and NLL (no downstream task accuracy measured).
5. **ARM (`rpi4`) runtime boundaries (`2026-12-17-RPI4-*`):**
   - Do NOT claim "Tenzo is faster than `bitnet.cpp` on ARM" generally: Tenzo ARM uses an **untuned AVX2→NEON compatibility translation** (`simd_arm_compat.h`), whereas `bitnet.cpp` uses native ARM NEON kernels (`TL1` / non-dotprod `I2_S`).
   - Do NOT carry laptop x86 numbers (`24.5 vs 14.9 tok/s`) onto ARM or vice versa; do NOT report any metric from pre-switch/mid-switch invalidated attempts (`e2e_fair_pp16`, `e2e_fair_pp128#1`, `e2e_fair_tenzo_pp16`); and do NOT generalize from one Raspberry Pi 4B (`Cortex-A72`, no dotprod) to all "ARM" or "edge" hardware.

## 2b. ARM Reference Rig (`rpi4`) Summary & Pending `B2_q8_v2`
- **What ran cleanly (`throttled=0x0` in 100% of samples, peak `77.9 °C < 80 °C`, `2147.50 MHz`, `swap Δ=0`):**
  - **`P1` + `B2-ARM` (`9fefffc`):** `13/13` planned queue items `valid` (`11/11` post-switch `performance` items on attempt `1`). `STREAM-Lite triad 4T = 4.004 [0.025] GB/s`. `bitnet.cpp` (`1.1794 GB/tok`) is **`memory-bound`** (`1.97→3.34→3.21 tok/s`, `3.79 GB/s = 0.95× triad`); Tenzo (`0.8516 GB/tok`, AVX2→NEON compat) is **`mixed`** (`1.37→2.45→3.59 tok/s`, `3.06 GB/s = 0.76× triad`, `4T/2T = 1.47×`). Observed `4T tg(Tenzo)/tg(bitnet)` = `1.119×` (`@pp16`, vs `1.385×` bytes prediction) and `1.090×` (`@pp128`, `3.51` vs `3.22` tok/s). Tenzo `lut` (`4.03`) beats translated `i2s` (`3.51` tok/s `@pp128`).
  - **`P2` (`85125e1`):** `EN16 int8_fused` (`0.9994`), `EN16 ternary_rot+α` (`1.0004`), and `UK32 int8_fused` (`0.9999`) all PASS within `[0.995, 1.005]`, and disparity ratios match (`1.0375` vs `1.0365`; `1.1184` vs `1.1162`); `UK32 ternary_rot+α` (`1.0018 [0.9973, 1.0061]`) misses `ci_hi <= 1.005` (`1.0 ∈ CI`, `std=1.26%`), yielding formal `розходиться`.
  - **`P3` (`T06`, `95ca6da`) & `Retest`:** At `4T` (`32Q/8KV, T=32K`), direct packed ternary KV runs `3.24×` faster than FP32 direct (`80.16` vs `259.54 ms`, `d/c=1.030`) with `7.1×` lower RSS (`55` vs `389 MB`). Cross-day retest (`pp128`) matches initial `B1` within `0.00–0.23%`.
  - **`B2-q8` Equal-Bytes Control (`B2_q8_v2`, completed `12:31 EET`):** `llama-quantize` (`--token-embedding-type q8_0`) in `tenzo-arm64-bench:latest` passed `verify_gguf_q8.py` (`331/331` non-embedding tensors byte-identical; `token_embd` `656.7 → 348.9 MB`; `0.8716 GB/tok` = `1.0235×` Tenzo) and exact `G6` parity. Both timed items passed (`valid`, attempt `1`, `2147.50 MHz`, `throttled=0x0`, `swap Δ=0`): native NEON `bitnet-q8` stays **`memory-bound`** (`1T 2.81 → 2T 4.40 → 4T 4.10 tok/s`, `3.57 GB/s = 0.89× triad`; `@pp128` `4.07` `KV f16` / `4.14 tok/s` `KV q8_0`, `RSS 923.7` vs `1217.1 MB`), gaining `+27.3–28.5%` over `bitnet-f16` and outperforming Tenzo compat on matched bytes (`tg(Tenzo)/tg(bitnet-q8) = 0.877×` `@pp16`, `0.849×` `@pp128`).

---

## 3. Full Reproducibility Commands (Data -> Analyses -> Figures & Tables)
- **Head-dim unit test & engine gates (`G6`, `PPL4`, `v2` parity):**
  - `python3 tools/reference/test_kv_ptq_head_dim.py`
  - `bash scripts/g6_check.sh <out_dir> && docker compose run --rm dev /app/cmake-build-debug/tenzo-inference -m /app/models/bitnet-1.58b-v2 -c 512 --kv-quant int8_fused --score ...`
- **All paper tables & core figures (offline from committed scores/CSVs, `rc=0`, `0` failures):**
  - `bash scripts/build_paper_figures.sh --strict` -> writes CSVs/PNGs (`matched_difficulty`, `decomposition`, `iso_loss_bits`, `flores5`, `h3`, `h4_ntrex`, `h1b`, `disparity_bpc`) and invokes `python3 scripts/build_paper_tables.py` (`results/paper/tables.{md,tex}`).
- **2026-12-17 Session Runs (`H4`, `H3/T51`, `H2-fi`):**
  - `H4`: `python3 scripts/run_h4_smollm2.py --corpus flores32` (after `MemoryMax=6G`), `python3 scripts/analyze_matched_difficulty.py --out results/2026-12-17_agent2/H4/matched_difficulty`, `python3 scripts/analyze_disparity_decomposition.py --out results/2026-12-17_agent2/H4/decomposition`
  - `H3/T51`: `python3 scripts/run_h3_flores.py --schemes S3V2+s4r32,S3V4+s4r32,S3V3+s4r32`, `python3 scripts/make_vbits_coverage.py`, `python3 scripts/analyze_pareto_bits.py --out results/2026-12-17_agent2/H3`, `python3 scripts/plot_pareto_bits.py`, `python3 scripts/analyze_iso_loss_bits.py --families token_r,char_C,v_bits --extra-coverage results/2026-12-17_agent2/H3/vbits_coverage.csv --extra-scores results/2026-12-17_agent2/H3/scores/bitnet --out results/2026-12-17_agent2/H3/iso_loss`
  - `H2-fi`: `python3 scripts/run_h2_flores11.py --model {bitnet,eurollm} --langs fi`, `python3 scripts/analyze_matched_difficulty.py --out results/2026-12-17_agent2/H2/matched_difficulty`, `python3 scripts/analyze_disparity_decomposition.py --out results/2026-12-17_agent2/H2/decomposition`, `for r in R ratio_lt4 fragility excess; do python3 scripts/analyze_fertility_vs_competence.py --set flores11 --response $r --out results/2026-12-17_agent2/H2/regression; done`, `python3 scripts/plot_h2_flores11.py`

---

## 4. Open Questions & Deferred Experiments
1. **`SmolLM2-1.7B` on `NTREX-24`:** Deferred past `08:30` `D5` cutoff (`24` UK articles `≤ 2047` tokens require ~10–14 h CPU runtime due to quadratic MHA attention). Note: even if completed, `SmolLM2` is English-trained (`κ_UK < 2.5` on FLORES).
2. **Definitive ternary vs competence control:** Needs an English-heavy full-precision model with `κ_UK ≥ 2.5` (or a second native-ternary model) to pass the pre-registered `H4` discriminator rule.
3. **Downstream multilingual evaluation:** Only NLL / PPL measured; a small parallel QA / reading-comprehension / needle check (e.g., OneRuler or Belebele subset) remains open.
4. **Additional runtime checks:** `bitnet.cpp` rebuilt with `Q8_0` `token_embd` row for strict equal-bytes kernel comparison; multi-CPU / governor generalization; logit-margin probe (`§5.2`).

---

## 5. Owner Action Checklist (Before Submission / Public Release)
- [ ] **Branch consolidation:** Review `git branch -a` / `git log --all` and merge/clean up experiment branches onto `master` *(note: `claude/REPO_HYGIENE.md` is not present in the workspace or git history)*.
- [ ] **Update `README.md` on `master`:** Align headline claims with Coordinator Corrections 1 & 2 (`24.5 vs 14.9 tok/s`, INT8 LM head attribution, no unconstrained quality/speed generalizations) and C++ changes (`public_claims_cpp.patch`).
- [ ] **Security / credentials:** Rotate/change passwords on laptops/servers used during cloud build sessions.
- [ ] **Manuscript finalization & venue choice:** Decide Abstract/Intro thesis framing (`paper/draft_v1.md` `§1`), verify `[key]` citations in `paper/related_work.md`, compile LaTeX tables (`results/paper/tables.tex`), and select target venue (e.g., **SlavicNLP 2027 @ EACL**, deadline **9 Jan 2027**, or UNLP / ACL SRW).
