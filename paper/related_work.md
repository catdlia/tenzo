# Related work notes (2026-11-25; verified & expanded 2026-12-18; novelty check of 2026-12-22 in the last section)

_Status markers: **[V 2026-12-18]** = verified directly against primary page (arXiv abs, ACL Anthology, GitHub, HuggingFace); **[V-unverified-PDF]** = found via search/redirect, primary OpenReview page gated by browser verification (details from snippets need manual PDF verification before final citation); **[S]** = seen in 2026-11-25 search result; **[K]** = known, not re-checked directly._

## Quantization × languages (closest)

- **[V 2026-12-18] Marchisio, Dash, Chen, Aumiller, Üstün, Hooker, Ruder, "How Does Quantization Affect Multilingual LLMs?"** — EMNLP Findings 2024, `arXiv:2407.03211v2`. Weight/activation quantization; non-Latin-script languages are hurt most and automatic metrics underestimate human-judged degradation. *Ours:* KV cache (`f16`/`q8_0`/`q4_0` and ternary), parallel content, mechanism (tokenization/fertility amplification vs representation).
- **[V 2026-12-18] Nirmal Thomas, "Language-Conditional Dequantization: Recovering What Quantization Steals from Non-English Languages"** — `arXiv:2608.11786` (Aug 2026). INT3 GPTQ **weights**, sub-4B models; 2–4× larger perplexity degradation on non-English; attaches per-language rank-2 LoRA dequantization adapters. *Ours:* KV cache, not weights; token-defined cache policies; ternary-native and `llama.cpp` `-ctk/-ctv` models.
- **[V 2026-12-18] Benjamin Marie & Atsushi Fujita, "The Uneven Impact of Post-Training Quantization in Machine Translation"** — `arXiv:2508.20893` (Aug 2025). Weight PTQ across 55 languages and 5 LLMs (1.7B–70B) in machine translation; low-resource/distant languages degrade unevenly. *Ours:* KV-cache quantization on matched parallel text and autoregressive KV-precision analysis rather than weight-only PTQ.
- **[V 2026-12-18] Everlyn Asiko Chimoto, Mostafa Elhoushi, Bruce A. Bassett, "Calibrating Beyond English: Language Diversity for Better Quantized Multilingual LLMs"** — **EACL 2026 (Long Papers, pp. 4822–4838)**, `DOI:10.18653/v1/2026.eacl-long.223`, `arXiv:2601.18306` *(upgraded from arXiv preprint to refereed EACL 2026 publication)*. Evaluates 8 GPTQ/AWQ weight calibration language settings across 10 languages on Llama-3.1 8B and Qwen2.5 7B. Relevant to our calibration-language discussion (EN+UK mix). *Ours:* KV-cache quantization and rotary/value-side precision rather than GPTQ/AWQ weight calibration.
- **[V 2026-12-18] Muhammad Rafif Priyo Waskito, Alfan Farizki Wicaksono, Alham Fikri Aji, Haryo Akbarianto Wibowo, "Multilinguality after Quantization: Low-Bits, Calibration Languages, Mixed-Precisions, and Cross-Linguality"** — Findings of ACL: IJCNLP-AACL 2026 (Nov 2026, pp. 155–180), `DOI:10.18653/2026.findings-aacl.9`. Studies 2–4 bit weight PTQ (GPTQ, mixed precision) and cross-lingual calibration transfer across language families. *Ours:* KV-cache quantization and token-defined cache windows rather than weight PTQ.
- **[V 2026-12-18] Mohammad Wathiq Soualhi, "The Multilingual Quantization Tax: Structural Collapse and Typological Fragility in Edge SLMs"** — `arXiv:2608.09941` (Jun 2026). Evaluates 4-bit weight quantization across 8 typologically diverse languages on edge SLMs (Gemma 4, Qwen 3.5) on MMLU ProX Lite and GlobalPIQA. *Ours:* KV-cache quantization parity across Slavic/parallel corpora and edge speed/memory profiling of KV-cache bit-widths (`-ctk/-ctv`) rather than 4-bit weight quantization.
- **[V 2026-12-18] Jian Chen, Zhuoran Wang, Jiayu Qin, Ming Li, Meng Wang, Changyou Chen, Yin Chen, Qizhen Weng, Yirui Liu, "KV-CoRE: Benchmarking Data-Dependent Low-Rank Compressibility of KV-Caches in LLMs"** — `arXiv:2602.05929v2` (Feb 2026). SVD-based low-rank compressibility (Normalized Effective Rank) of KV caches across English instruction data and a multilingual VisR-Bench query split (15 languages stated, 14 rows printed; not parallel text). Reports cross-lingual compressibility variation exceeding cross-domain variation and rank collapse in lower-resource languages. *Ours:* Closest KV-side prior work; studies **quantization** (`f16/q8_0/q4_0` and ternary) rather than SVD low-rank compressibility, uses content-matched parallel text (`FLORES`/`NTREX`, including Ukrainian and Slavic languages), and measures both BPB/PPL and on-device KV speed/RSS.
- **[V-unverified-PDF] Anonymous (ACL ARR Oct 2026, #9596), "Equal Tokens, Unequal Losses: Fixed KV-Cache Budgets Penalize High-Fertility Languages"** — `https://openreview.net/forum?id=57mHZnnuEe` *(primary OpenReview page blocked by anti-bot browser check; summary from Google Search snippets — verify PDF manually before citing)*. Studies **KV-cache eviction** with fixed absolute token budgets vs proportional retention-matched budgets, showing higher-fertility languages lose proportionally more content under fixed-token caps. *Ours:* Same structural mechanism (token-defined cache policies amplify fertility disparities) applied to **KV-cache quantization** (mixed-precision recent-token windows and per-token bit-width quantization) rather than token eviction, and measured on parallel texts plus `llama.cpp` `-ctk/-ctv`.
- **[V-unverified-PDF] "Does Quantization Affect Multilingual Reasoning Behavior?"** — `https://openreview.net/forum?id=bTpo0VxebI` (ACL ARR; *primary OpenReview page blocked by anti-bot browser check*). Examines quantization effects on multilingual chain-of-thought reasoning consistency. *Ours:* KV-cache quantization disparity on parallel text and low-bit inference rather than multilingual CoT reasoning drift.
- **[V 2026-12-18] Karl Audun Borgersen & Morten Goodwin, "English K_Quantization of LLMs Does Not Disproportionately Diminish Multilingual Performance"** — `arXiv:2503.03592v4` (v1 Mar 2025, v4 Jan 2026). Llama-3.3-70B, `llama.cpp` weight k-quants with English / Norwegian / Malayalam importance matrices on MixEval; finds no disproportionate harm. **Counterpoint to cite** (weight k-quants, 70B scale, 4–6 bit widths). *Ours:* Shows large disparity on smaller models and specifically in **KV-cache** quantization (`-ctk/-ctv`) across parallel corpora.
- **[V 2026-12-18] `ggml-org/llama.cpp` Community Discussions `#21297` & `#20969` (Mar–Apr 2026)** — `#21297` (*Per-layer, per-channel adaptive K-cache quantization for Qwen2.5 and Qwen3*, Apr 2026) documents severe K-cache `q4_0`/`q4_1` perplexity collapse on Qwen2.5 (`>1500–3900` PPL), adaptive per-layer K compression, and an ad-hoc 6-name Korean transliteration prompt sanity check (plus multilingual character corruption when QJL precision is too low); `#20969` (*TurboQuant*, Mar 2026) documents `Qwen2.5-1.5B` K/V norm disparity (`182×`: K mean norm `778.6` vs V `4.3`) and GPU decode slowdowns under `-ctk/-ctv` `q4_0`. *Ours:* Systematic, reproducible evaluation of stock `llama.cpp` `-ctk/-ctv` (`f16`, `q8_0`, `q4_0`) across parallel multilingual corpora and Raspberry Pi 4B CPU speed/memory profiling.

## Tokenization disparity & cost audits

- **[S] Petrov, La Malfa, Torr, Bibi, "Language Model Tokenizers Introduce Unfairness Between Languages"** — NeurIPS 2023, `arXiv:2305.15425`. Up to 15× tokenization-length differences on FLORES-200. *Ours:* Our "token-defined cache policy" argument builds directly on this fertility asymmetry.
- **[S] Arnett, Chang, Bergen, "A Bit of a Problem: Measurement Disparities in Dataset Sizes Across Languages"** — SIGUL @ LREC-COLING 2024, `arXiv:2403.00686`. Byte premiums for 1155 languages on content-matched text. Relevant to why BPB hides or exposes per-character/per-byte cost differences.
- **[V 2026-12-18] Avijit Roy, Proma Roy, Hrishitva Patel, "Measuring the Tokenization Premium: A Cost Audit for Underserved Language Communities"** — `arXiv:2608.09046` (Aug 2026). Introduces Tokenization Equity Audit (TEA) across 6 languages (up to 4.5× Qwen2.5/Mistral token premiums for Bengali), linking premiums to API cost, latency, and shorter effective context windows. *Ours:* Connects tokenizer premium specifically to KV-cache quantization distortion and per-byte KV memory/speed on edge CPUs.
- **[V 2026-12-18] Boris Ruf & Marcin Detyniecki, "The Language Energy Tax: Tokenization, Prompt Language, and Inference Cost in Multilingual LLMs"** — `arXiv:2612.18774` (Dec 2026). Audits 14 languages on FLORES+ and Belebele, showing token counts explain 92.6–98.9% of within-model inference energy variation. *Ours:* Extends the "tokenization tax" lens from prompt/decode energy to KV-cache quantization error and ARM memory-bandwidth trade-offs.
- **[V 2026-12-18] Volodymyr Ovcharov, "Tokenizer Fertility and Zero-Shot Performance of Foundation Models on Ukrainian Legal Text: A Comparative Study"** — `arXiv:2605.14890v2` (May 2026). Measures 1.6× tokenizer fertility variation across 7 foundation models on 273 Ukrainian EDRSR court decisions (e.g., Qwen 3 consuming 60% more tokens than Llama models). *Ours:* Grounds Ukrainian fertility asymmetry empirically on parallel benchmarks and evaluates its impact under KV-cache quantization.

## KV-cache quantization & compression methods (background; English-centric evaluations)

- **[S]** KIVI (2-bit, per-channel K / per-token V);
- **[S]** KVQuant (non-uniform, outliers);
- **[S]** Coupled Quantization (1 bit/channel; uses a 128-token sliding window, analogous to our recent window);
- **[S]** AQUA-KV;
- **[S]** AnTKV;
- **[S]** GSRQ;
- **[S]** E8 lattice key quantization.
- **[V 2026-12-18]** **Yi Su et al., "Accurate KV Cache Quantization with Outlier Tokens Tracing"** — ACL 2025 Long (`10.18653/v1/2025.acl-long.631`, pp. 12895–12915). *Ours:* Token/channel outlier tracing for KV quantization evaluated on standard English benchmarks, without multilingual/fertility analysis.
- **[V 2026-12-18]** **Qian Tao, Wenyuan Yu, Jingren Zhou, "AsymKV: Enabling 1-Bit Quantization of KV Cache with Layer-Wise Asymmetric Quantization Configurations"** — COLING 2025 (`2025.coling-main.158`, pp. 2316–2328). *Ours:* Asymmetric K/V layer-wise bit allocation; does not study cross-lingual/script disparities.
- **[V 2026-12-18]** **Xing Li et al., "KVTuner: Sensitivity-Aware Layer-Wise Mixed-Precision KV Cache Quantization for Efficient and Nearly Lossless LLM Inference"** — `arXiv:2502.04420v5` (2025). *Ours:* Sensitivity-aware K/V precision tuning without multilingual disparity evaluation.
- **[V 2026-12-18]** **Amir Zandieh, Majid Daliri, Majid Hadian, Vahab Mirrokni, "TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate"** — `arXiv:2504.19874` (Apr 2025). Data-oblivious online vector quantization for MSE and inner-product preservation. *Ours:* Algorithmic VQ without multilingual parallel evaluation or standard `-ctk/-ctv` CPU deployment measurements.
- **[V 2026-12-18]** **Utkarsh Saxena & Kaushik Roy, "KVLinC: KV Cache Quantization with Hadamard Rotation and Linear Correction"** — `arXiv:2510.05373` (Oct 2025). Hadamard rotation + linear correction; LongBench evaluation is English tasks. *Ours:* Tests rotation/Hadamard KV quantization across matched multilingual/Slavic texts rather than English-only LongBench.
- **[V 2026-12-18]** **Alex Chen, Renato Geh, Aditya Grover, Guy Van den Broeck, Daniel Israel, "The Pitfalls of KV Cache Compression"** — `arXiv:2510.00231v2` (Sep 2025 / May 2026). Eviction bias in multi-instruction prompts and fair eviction. Not about languages, but shares the structural argument that a uniform cache policy is not neutral across inputs.
- **[V 2026-12-18]** **Xiabin Zhou et al., "DynamicKV: Task-Aware Adaptive KV Cache Compression for Long Context LLMs"** — Findings of EMNLP 2025 (`10.18653/v1/2025.findings-emnlp.426`, `arXiv:2412.14838`, pp. 8042–8057) *(citation upgraded from title-only to EMNLP 2025 Findings)*. Task-aware layer-wise KV token eviction. *Ours:* Eviction rather than quantization; does not examine parallel multilingual disparity.
- **[V 2026-12-18]** **Tao Zhang, Ziqian Zeng, Hao Peng, Huiping Zhuang, Cen Chen, "MixKVQ: Query-Aware Mixed-Precision KV Cache Quantization for Long-Context Reasoning"** — ACL 2026 Long (`10.18653/v1/2026.acl-long.326`, pp. 7189–7204). Query-aware mixed precision for long-CoT reasoning. *Ours:* Monolingual/English reasoning focus rather than cross-lingual parallel text disparity.
- **[V 2026-12-18]** **Lorenz K. Muller et al., "KVarN: Variance-Normalized KV-Cache Quantization Mitigates Error Accumulation in Reasoning Tasks"** — `arXiv:2606.03458` (Jun 2026). Calibration-free variance normalization for autoregressive decoding error accumulation. *Ours:* Focuses on reasoning accumulation rather than cross-lingual disparities or ARM edge hardware profiling.
- **[V 2026-12-18]** **Gil Jae Song & Sungjoo Yoo, "PN-Mix: Pair-Norm Guided Mixed-Precision Key Cache Quantization for Efficient Long-Output LLM Inference"** — `arXiv:2610.19605` (Oct 2026); **Minsoo Cheong, Donghyun Son, Sungjoo Yoo, "Tailoring the Quantization Space for 1-Bit KV Cache Compression" (`TaSQ`)** — `arXiv:2610.03027` (Oct 2026). *Ours:* Advanced mixed-precision/1-bit K-cache algorithms evaluated on English/long-output tasks rather than language fairness.
- **[V 2026-12-18]** **Jian Zhang, "Faster than FP8 Without FP4 Hardware: 4-bit KV-Cache Decoding on Hopper GPUs"** — `arXiv:2611.30027v3` (Nov/Dec 2026). Shows 4-bit KV caches can decode slower than FP8 when dequantization instruction counts bottleneck the kernel. *Ours:* Complements our Raspberry Pi 4B `llama.cpp` `-ctk/-ctv` CPU study by testing whether `q8_0`/`q4_0` KV quantization actually speeds up or slows down decode on a bandwidth-constrained ARMv8.0 edge CPU.
- **[V 2026-12-18]** **Yekyung Kim, Jenna Russell, Marzena Karpinska, Mohit Iyyer, "One ruler to measure them all: Benchmarking multilingual long-context language models"** — `arXiv:2503.01996v3` (Mar/Sep 2025). Multilingual long-context benchmark across 26 languages (synthetic retrieval/aggregation; candidate downstream evaluation check). *Ours:* Benchmark suite for uncompressed long-context models rather than a KV-cache quantization disparity study.

These evaluate essentially on English (WikiText-2, C4, LongBench) or uncompressed multilingual long-context tasks. That is the gap we point at; cite representative works without overclaiming.

**Novelty check (2026-11-25; repeated 2026-12-18 across arXiv, ACL Anthology, OpenReview, OpenAlex, and GitHub `ggml-org/llama.cpp`):** No published or preprint work found that directly measures **KV-cache quantization** loss across languages on content-matched parallel texts (`FLORES`/`NTREX`) or systematically benchmarks `llama.cpp` `-ctk/-ctv` across non-English languages and edge ARM hardware. Two adjacent KV-cache works exist (`KV-CoRE` `arXiv:2602.05929` on SVD low-rank compressibility, and the anonymous Oct 2026 ARR submission *Equal Tokens, Unequal Losses* `openreview.net/forum?id=57mHZnnuEe` on fixed-token-budget KV eviction vs token fertility — the latter contemporaneous within `<3 months` of Jan 9, 2027 and gated on OpenReview, requiring manual PDF verification by authors before final submission). Full search log in `results/2026-12-19_pi_llamacpp/NOVELTY_CHECK.md`.

## Ternary-native LLMs and runtimes

- **[K]** BitNet b1.58 (`arXiv:2402.17764`);
- **[V 2026-12-18]** **Shuming Ma et al., "BitNet b1.58 2B4T Technical Report"** — `arXiv:2504.12285v2` (Apr 2025);
- **[V 2026-12-18]** **Jinheng Wang et al., "Bitnet.cpp: Efficient Edge Inference for Ternary LLMs"** — ACL 2025, `arXiv:2502.11880` — TL and I2_S kernels;
- **[V 2026-12-18]** **Hongyu Wang, Shuming Ma, Furu Wei, "BitNet a4.8: 4-bit Activations for 1-bit LLMs"** — `arXiv:2411.04965` (Nov 2024) — 4-bit activations + 3-bit KV cache evaluated on English zero-shot tasks;
- **[K]** Spectra/TriLM (`arXiv:2407.12327`);
- **[V 2026-12-18]** **Ziang Duan et al., "Unified Lookup-Table Inference with Signed-Digit K/V Caches for Ternary LLMs"** — `arXiv:2608.03229` (Aug 2026) — systems-side LUT K/V inference for ternary models (no multilingual/Slavic disparity evaluation).

## Data, benchmarks, and Slavic Gemma-2 adaptations

- **[K]** FLORES-200 (NLLB team, CC-BY-SA 4.0);
- **[K]** NTREX-128 (Federmann et al. 2022);
- **[K]** EuroLLM-1.7B;
- **[K]** Qwen2.5;
- **[V 2026-12-18]** **Mykola Haltiuk & Aleksander Smywiński-Pohl, "On the Path to Make Ukrainian a High-Resource Language"** — Proceedings of UNLP 2025, `DOI:10.18653/v1/2025.unlp-1.14` (introduces 60B-token **Kobza** Ukrainian corpus and Modern-LiBERTa).
- **[V 2026-12-18]** **Yurii Paniv et al., "Data-Efficient Adaptation of Multilingual LLMs to Ukrainian"** — Proceedings of UNLP 2026 (`2026.unlp-1.14`, pp. 155–168). Uses vocabulary surgery for tokenizer adaptation alongside unlabeled/parallel data. *Ours:* Evaluates how standard vs adapted tokenizers interact with KV-cache quantization, complementing tokenizer-adaptation efforts.
- **[V 2026-12-18]** **Anton Alexandrov, Veselin Raychev, Dimitar I. Dimitrov, Ce Zhang, Martin Vechev, Kristina Toutanova, "BgGPT 1.0: Extending English-centric LLMs to other languages"** — `arXiv:2412.10893` (Dec 2024), building on **Alexandrov et al., "Mitigating Catastrophic Forgetting in Language Transfer via Model Merging"** (EMNLP Findings 2024, `DOI:10.18653/v1/2024.findings-emnlp.1000`). Adapts `Gemma-2-9B` and `27B` to Bulgarian via continual pretraining (>100B BG+EN tokens) + Branch-and-Merge; **explicitly avoids vocabulary extension** to preserve deployment compatibility (`vocab_size=256000`, `GemmaTokenizer`, `added_tokens_decoder=249` verified on `INSAIT-Institute/BgGPT-Gemma-2-9B-IT-v1.0`). *Ours:* Directly relevant because keeping the unchanged Gemma-2 tokenizer during Slavic CPT preserves cross-lingual tokenizer fertility differences when KV-cache quantization is applied.
- **[V 2026-12-18]** **Anton Alexandrov, Hanna Yukhymenko, Martin Vechev (INSAIT / ETH Zurich), "Announcing MamayLM, an efficient state-of-the-art Ukrainian LLM"** — HuggingFace blog (Apr 23, 2025) & `INSAIT-Institute/MamayLM-Gemma-2-9B-IT-v0.1`. Adapts `Gemma-2-9B` to Ukrainian via 75B UK+EN continual pretraining + model merging (inspired by Branch-and-Merge / Layer Swapping) + synthetic/translated SFT; retains the exact Gemma-2 tokenizer (`vocab_size=256000`, `GemmaTokenizer`, `added_tokens_decoder=249`, no vocabulary extension). *Ours:* Ideal Slavic-adapted testbed (paired with `BgGPT` / base `Gemma-2`) for isolating whether domain/language CPT fixes KV-cache quantization disparity when the tokenizer stays unchanged.

## Novelty check of 2026-12-22 (KV cache x languages x bits)

**Result: no work found that measures how many bits per KV-cache element different languages need, and none that measures KV-cache quantization loss on parallel texts.** One work could not be opened (see "Not verified"). Nearest neighbours: KV-CoRE (KV cache x languages x *rank*), FlagRot (one 2-bit table with German and Chinese), and the anonymous eviction paper.

How it was checked. The twelve papers of the first table, and arXiv:2612.03029, were read to the last line with appendices: 2612.03029 by the paper agent, the twelve by helper agents that returned exact quotes; a sample of the quotes was found again in the texts. "Not stated" means the paper does not say it. "[calc]" is our arithmetic. Search: arXiv API (12 queries on KV cache with multilingual / languages / tokenizer / fertility, quantization with Ukrainian / Slavic / parallel text / bit width across languages) and 6 web searches. A search cannot prove absence.

| work | what is compressed | bits | models | languages | parallel text | bits or memory per language |
|---|---|---|---|---|---|---|
| FlagRot 2611.03992v1 (2 Nov 2026) | KV cache, selective Hadamard rotation; KL in a simulator, tasks in vLLM | K and V 2, 3, 4 | 15, one Qwen2.5 (7B) | English; **Table 17: German and Chinese Wikipedia, 2 bits, 2 models** | no | no |
| CarrierKV 2611.26857v1 (19 Nov 2026) | KV cache; removes the constant part of the key | K 4.5, 3.5, 3, 2, FP8; V 4; weights also 4 bit | Qwen3-4B/8B, Llama-3.2-3B, Gemma-3-4B | not stated; no result per language | no | no |
| Shah & Kukkala 2612.03029v1 (2 Dec 2026) | KV cache, local affine grids; restores the key offset | 2, 3, 4 | 8 in the survey, Qwen2.5-1.5B and 7B for the cause | English | no | no |
| WUSH-KV 2609.38121v1 (29 Sep 2026) | KV cache, data-adaptive transforms, SGLang | 2, 3, 4 | Qwen3-4B/8B/32B | none named besides standard English sets | no | no |
| OSCAR 2605.17757v2 (NeurIPS 2026) | KV cache, calibrated rotation, SGLang | 2; baselines 3.25 and 4.25 | Qwen3, GLM, Gemma 4, MiniMax | not stated; no result per language | no | no |
| KVLinC 2510.05373v1 (6 Oct 2025) | KV cache, Hadamard on values, trained correction | 2 | Llama, **Qwen2.5-1.5B/3B/7B**, Qwen3 | LongBench: "14 english language tasks"; others not stated | no | no |
| RotateKV 2501.16383v2 (IJCAI 2025, venue not printed in the file) | KV cache, rotation with channel reordering | 4, 3, 2 | LLaMA-2/3, Mistral, LLaVA; no Qwen | not stated | no | no |
| Xu et al. 2606.09864v3 (NeurIPS 2026) | KV cache, safety, simulated by hooks | 8, 6, 5, 4, 3, 2 | 9 + Qwen2.5-72B, Yi-34B, OLMo-2 | not stated; no result per language | no | bits per *model*, not per language |
| KV-CoRE 2602.05929v2 | KV cache by SVD truncation, **no quantization** | none (rank ratios) | Qwen3, Gemma 1, Mistral, Phi-3, LLaMA-2 | English and 14 printed others, **Czech, Croatian, Slovenian**; no Ukrainian | no | effective rank per language |
| Marie & Fujita 2508.20893v1 | weights; "KV cache remain in higher precision" | 4, 2 | Qwen3, Llama | WMT24++; Polish in the tables, Ukrainian not named | yes, translation (COMET) | no |
| Soualhi 2608.09941v1 | weights | nf4 only | Gemma 4, Qwen 3.5 (2B, 4B) | 8 with Russian | partly (accuracy tasks) | no; the word "tax" means lost accuracy |
| Thomas 2608.11786v1 | weights | 3 | Qwen2.5-3B, Llama-3.2-3B | 9 with Russian | not described as parallel | no |
| Mohamed & Weinberger 2612.13913v1 | nothing is quantized; length of reasoning traces | none | Llama, Mistral, Command, Qwen3, Haiku | English, Arabic, Thai, Hindi, Bengali, Telugu | question IDs | no |

### What each means for us

- **FlagRot.** Whole-head Hadamard with a uniform 4-bit grid helps 14 of 15 models and hurts Qwen2.5-7B (KL +19.7 %, Table 25); with NVFP4 it hurts several more. It names the constant offset of the Qwen2.5-7B keys and subtracts it; the KL after that is not printed, so the size of the repair is unknown. Keys and values are always quantized together there. Table 17 (2 bits): against WikiText-2 the KL of German and Chinese is *lower* on Qwen3-8B; on Llama-3.1-8B too without KIVI, and higher with KIVI [calc]. Against PG-19 it is higher on both models. **Genre moves the result as much as language, so only parallel text can carry a language claim.** The paper itself draws no conclusion about languages.
- **CarrierKV.** The constant part holds 61 to 73 % of the key energy; removing it before rotary positions lowers the loss (Qwen3-4B, perplexity increase 0.917 to 0.204). Rotation alone makes three of four models worse with NVFP4. No Qwen2.5.
- **2612.03029.** Cause of the collapse of Qwen2.5-1.5B and 7B shown by intervention: the offset from the bias of the key projection. Their "rotated bias" is about rotary positions, not about Hadamard rotation. No 0.5B, 3B, 14B, 32B; no llama.cpp types.
- **WUSH-KV, OSCAR, RotateKV.** Hadamard is enough at 4 bits and not at 2 on the models they test. OSCAR: at 2 bits values alone cost almost nothing on Qwen3-8B, keys alone cost most (Table 32), but with its own rotation, clipping and unquantized first and last tokens. OSCAR already uses the unit "bits per element" for a KV cache. It cites arXiv:2502.15075 for "keys should get more bits than values"; that paper was not opened.
- **KVLinC.** At 2 bits, rotated keys and values quantized per token break Qwen2.5-1.5B, 3B and 7B (Table 1). **Qwen3-1.7B/4B/8B break there too**, so the 2-bit failure is wider than our 4-bit one and may be another effect. It mentions the bias in Qwen2.5 projections but does not connect it to the failure.
- **Xu et al.** At 4 bits keys alone break Qwen2.5-7B (92.2 % of refusals flipped, values alone 0.6 %, Table 53); perplexity 6.52 to 44985; **Qwen2.5-72B survives** (3.71 to 4.09, Table 15). Rotation does not repair 7B (90.3 to 78.6 %, Table 66). So "a small one breaks, a big one does not" is already visible there (caution: the appendix describes the 72B quantizer as per channel, the 7B preset is per token, so the two rows may not be the same setting).
- **KV-CoRE: the main counter-argument to the bits thesis.** Every non-English language has a *lower* effective rank than English in six models (Table 1; LLaMA-2 is erratic), and Finnish, the example given, has "higher resilience to compression". Taken literally this predicts that Ukrainian needs fewer resources, not more. Rank is not bits, and the texts are not parallel, but the paper must be cited and answered. In it keys are *more* compressible than values, the opposite of the picture for quantization, which shows that rank does not predict quantization loss.
- **Soualhi** suggests, without measuring it, that Cyrillic text is cut into more tokens and that this compounds precision loss. "Quantization tax" is taken; if we use "memory tax" it must be defined as memory.
- **Marie & Fujita.** At 2-bit weights Polish loses more COMET points than French in 9 of 10 cases [calc]; the authors do not compare the two, and warn that the metric is not comparable between languages. The paper lists KV-cache quantization as future work.
- **Thomas.** From the printed perplexities, Russian loses about 1.6 to 1.7 times more than English as a perplexity ratio and about 3.2 to 3.6 times more as relative loss [calc]: **the size of a language gap depends on the metric.**
- **Mohamed & Weinberger.** Generated reasoning grows more slowly than the token ratio, so "Ukrainian needs k times more tokens" holds for a given text, not for free generation.

### The "more tokens, more cache" half is not new either

- Signe, Pilchen, Yvon, Grave, "To Each Language Its Tokenizer" (Findings of EMNLP 2026, 2026.findings-emnlp.1019; read in part): one cache entry per token; tables of cache cost; its own tokenizers cut the cache by about 30 % on Bulgarian and 22 % on Croatian against Gemma-3. Ukrainian is not among its languages as far as a text search shows.
- Somide, "The African Language Tax" (arXiv:2606.24460) and Serval, "The Invisible Language Tax" (arXiv:2609.39001): price and context per token; found by search, not read in full.
- `Gagan-453/evicted-in-translation` (GitHub, created 14 Dec 2026; README read): parallel FLORES+ and KV-cache *eviction*; counts broken words, "There is no quality evaluation here". Shows that others are moving into this area now.

### Not verified

- **"Equal Tokens, Unequal Losses: Fixed KV-Cache Budgets Penalize High-Fertility Languages"** (openreview.net/forum?id=57mHZnnuEe): the page asks for a browser check, which we do not bypass; no copy on arXiv or by title search. By its title it is about a fixed budget of *tokens* (eviction). Whether it also has a bits experiment is **not known**. Owner: open it signed in and look for any quantization result. This is the one work that could change the result above.
- The dataset of Marie & Fujita with scores for all WMT24++ directions may hold Ukrainian; not opened, and it is about weights.

### If B1 is confirmed, what would still be ours

Bits per element at equal loss for each language, on parallel text; the product tokens x bits; Ukrainian and other Slavic languages; the block types of a deployed engine. Not ours: unequal loss between languages as such, a gap that grows at fewer bits (weights: Marie & Fujita), more tokens meaning more cache, keys worse than values, rotation that can hurt, the cause of the Qwen2.5 collapse.

## Novelty check of 2026-12-22, second question: "an English-only check is the best case"

**Result: for the KV cache we did not find a work that shows it. For weights it is known, almost word for word.** Search: arXiv API (14 further queries) and 3 web searches; a search cannot prove absence. "Equal Tokens, Unequal Losses" is still not opened and could change this.

| work | what it already says | what it does not cover |
|---|---|---|
| Marchisio et al., arXiv:2407.03211v2, main text read up to the references (section 4.3, Table 5) | "Under most settings, English degrades less than the average of all others." Weights; also weights with 8-bit activations. Metric: relative change of accuracy | the KV cache; loss on parallel text. **Exceptions in the same table:** 103B, average over tasks, W8A8-sq: English -1.2 %, all others -0.7 %; W4-g: -2.0 % against -1.5 %. "Less than the average" is weaker than "least of all" |
| Thomas, 2608.11786v1 | 3-bit weights: English has the smallest perplexity ratio (1.39 against up to 3.65); on MMLU with Llama English loses more than Russian | the cache; text not described as parallel |
| Soualhi, 2608.09941v1 | 4-bit weights: Russian loses more than English in three of four models, within noise in the fourth | the cache |
| Al Hakim et al., 2601.12033v2 (abstract and a text search only) | safety damage "especially pronounced in non-English settings" | the cache is not mentioned |
| Borgersen & Goodwin, 2503.03592v4 (abstract and a text search only) | **against:** k-quantized Llama-3.3-70B, English and Norwegian, no significant difference | the cache |
| KV-CoRE, 2602.05929v2 | **against, for the cache:** English has the highest effective rank, so it is the *worst* case for low-rank compression | quantization |

### Will a reviewer say "this is the same thing"?

Probably yes, for the general message. What honestly differs:

1. **Where the error is.** Quantized weights are the same error for every text. A quantized cache is an error in the stored text itself, one entry per token, so a language with more tokens stores more entries with errors. Whether this makes the loss larger is not shown by us.
2. **Parallel text and a registered rule.** Prior work compares accuracy on tasks or perplexity on texts that are not parallel.
3. **A consequence for a user of a deployed engine:** the cache type chosen in English, then tested in seven languages (V4).

What does **not** differ and must not be used: "no calibration is involved" (nf4 in 2608.09941 needs none either); "non-English users are harmed more" as a discovery.

**The measure decides.** Thomas's own numbers give a gap of about 1.7, 2.5 or 3.5 times, depending on the measure (see above). In our 13 models with 8 languages English has the fewest tokens every time, and per *token* it is the most harmed language in Apertus-8B (`results/paper/NTREX8_REVIEW.md`, exploratory).

Allowed wording: "for weights, English was reported to degrade less than the average of other languages \citep{marchisio-etal-2024-quantization}; we did not find this measured for the KV cache". Not allowed: "first".

## Novelty check of 2026-12-22, third question: "the cache is dearer for languages the card does not declare; adaptation removes the surcharge" (thesis D)

**Nearest work: Marie & Fujita, arXiv:2508.20893v1. It has both halves of the idea, for weights, and the second half did not work for them.**

**Result: for a quantized KV cache we found neither half. For weights the first half is reported, and the second was tried at least twice without a clear effect.** Search: 7 web searches, 10 arXiv API queries, full texts as named below. A search cannot prove absence.

| work | declared or undeclared languages | base -> adapted | what it does not cover |
|---|---|---|---|
| **Marie & Fujita, 2508.20893v1** (word search in the full text) | yes, weights: Qwen3 and Llama 3.1 can translate some languages "outside their official training data. However, quantization substantially degrades performance for these lower-resource languages" | **tried once:** Llama-3.1-Swallow-70B (200B Japanese tokens), "to test the hypothesis that more language-specific models may be less sensitive to quantization for tasks in that language. **As no clear trend emerged, we excluded this model**" (footnote 11). No numbers | the cache: "activations and the KV cache remain in higher precision"; they name KV-cache quantization as future work |
| **"Lightweight but Linguistically Fair?", 2610.18343** (word search in the full text) | no | **one pair:** Llama 3.1 8B and GENBA-10B (English, German, Bavarian), "a closely related parent-model comparison"; also LeoLM, Teuken. "four-bit robustness does not follow linguistic specialisation"; GENBA-10B is "among the models most affected by GPTQ-4". Table 11, GPTQ-4, change in points: parent Bavarian -1.0, German -0.5, English +2.9; adapted -3.4, -5.3, -11.2 | the cache; accuracy on 618 questions, not KL on running text |
| Marchisio et al., 2407.03211v2, section 4.3, Figure 2 | continuous version: loss against data size in mC4, R2 = 0.24 (W8) and 0.63 (W4), Command 103B, nine languages. Names "languages excluded from training" as an extension | no | the cache; the training data of the model itself is unknown to them |
| "kv-cache-low-resources", GitHub repository with a paper draft (Zenodo 10.5281/zenodo.24619734) | **the cache, by language:** low-rank projection, English, Spanish, Finnish, Quechua, Qwen3-1.7B and Llama-3.2-3B, parallel FLORES. English-only calibration costs Quechua +0.601 and +0.524 nats per token | no; adapts the *projector* with 5k tokens, not the model | quantization. **Against us:** with calibration in the same language Quechua loses no more than others (FLORES, Qwen3-1.7B, late values: -4.0 % perplexity against +2.4 % Spanish, +3.9 % Finnish) |
| KV-CoRE, 2602.05929v2 | "languages with limited pretraining coverage (e.g., Arabic, Slovenian, Finnish) exhibit unusually low" effective rank, "indicating higher resilience to compression". **The opposite sign**, for rank | no | quantization |
| Choenni & Titov, M-Wanda, EMNLP 2025 (word search) | pruning: loss "especially in underrepresented languages" | no | quantization, the cache |
| Ogueji et al., 2211.02738 (abstract) | **against:** some sparsity levels "may aid, rather than disproportionately impact" low-resource languages (mBERT) | no | decoders, the cache |

### What this means for thesis D

1. **D1 alone is weak as news.** "Compression hurts languages the model knows less" is the general message of the weights literature. New: the cache, a bit-valued measure, a frozen table of declared languages.
2. **D2 is the part that could be new.** Two works asked it for weights with one pair each and saw no clear effect. Several pairs with the same tokenizer and a rule written before the data would be a real addition, whatever the sign.
3. **Two cache works point the other way** (KV-CoRE; the Quechua study with matched calibration). Both use low rank, not quantization. They must be cited, not left for a reviewer to find.
4. The Quechua study uses two of our models and the same FLORES source. "First to look at the KV cache by language" is not allowed.

Allowed wording: "for quantized weights, larger losses were reported for languages outside the official training data \citep{marie-fujita-2025-uneven}; one adapted model showed no clear trend there". Not allowed: "first", "nobody asked".

### Not verified

- The two main works were searched by words, not read to the last line. If D becomes the main thesis, read both in full and add 2610.18343, the Quechua study, Choenni & Titov and Ogueji et al. to `references.bib` after a check of the entries.
- Whether the Quechua study has appeared as a paper.
- "Equal Tokens, Unequal Losses": opened on 23.12, see the end of this file.

## Full reading of 2026-12-22 (17:20) for the plan "pattern -> consequence -> cure -> tool"

Read: the whole main text of the six works named by the coordinator (appendices by word search only, except appendix F of KVTuner, which was read), plus the main results of 2505.20276 and the abstract, method outline and calibration parts of KVmix and MultiAlloc.

| work | what was measured | languages | bits | cache or weights | how we differ, in one sentence |
|---|---|---|---|---|---|
| **KVTuner**, 2502.04420v5, ICML 2025 | per-layer key/value bit pairs found by offline search on GSM8K; accuracy on GSM8K, GPQA, 20 LongBench tasks; word perplexity on wikitext | no language comparison; no word on multilingual data | 2, 4, 8 per layer; mean 3.25 to 5.96 | cache | It states that layer sensitivity is "independent of the input prompts and even domains", shown for three models on 20 prompts each of two data sets (GSM8K and the multi-turn set multiturn-softage; section 4.5 and appendix F); it gives no analysis by language. |
| **Calibrating Beyond English**, 2601.18306v1, EACL 2026 | perplexity change when the calibration set changes language, equal token budget; XNLI, XStoryCloze, Global MMLU | en, fr, sw, zh, xh, st, zu, yo, ig, ha; no Slavic | 4 | weights (GPTQ, AWQ, Any4) | It changes the calibration text of weights; we measure the cache, where our formats need no calibration text, and ask how many bits a language needs. |
| **Waskito et al.**, 2026.findings-aacl.9 | GPTQ and two mixed-precision variants, calibration in the target or another language; perplexity on parallel FLORES+ devtest, seven tasks | en, ta, id, sw, zh; relatives by perplexity; no Slavic | 2, 3, 4 | weights | Mixed precision there is a means to a better 2-bit model at the same budget; it does not compare how many bits languages need, and it does not touch the cache. |
| **Marie & Fujita**, 2508.20893v1 | COMET of translation, both directions, 55 languages; tables for six | ja, fr, **pl**, bn, ml, zu in tables | 4, 2 | weights | They say "the worse the baseline score of a language, the more it suffers", for translation quality and weights; "Future research should incorporate activation and KV cache quantization". |
| **Thomas (LCD)**, 2608.11786v1 | perplexity ratio INT3/FP16 on 32 samples per language; Global MMLU; per-language low-rank repair | en, ar, ja, zh, hi, **ru**, fr, es, ko; not parallel | 3 | weights | A repair with one adapter per language for weights; it needs training and the language of the input, a cache plan needs neither. |
| **ONERULER**, 2503.01996v3, COLM 2025 | retrieval and counting tasks at 8K to 128K tokens | 26, with **pl, uk, cs, ru, sr** | none | no quantization at all | A benchmark without compression; it can serve as our task, not as a competitor. |

**Two works found on the way, closer to our plan than some of the six:**

| work | why it matters |
|---|---|
| **Mekala et al., 2505.20276v3**, "to appear in EMNLP 2025" (arXiv comment) | **ONERULER with quantized *weights*, 26 languages, 8K/64K/128K.** Drops grow with length; under 4 bits other languages lose more than English ("up to five times"): high-resource -14 % with BNB-nf4, low-resource -8.4 %, English -2.1 to -4.6 %. No steady order between high- and low-resource languages. The cache is not quantized. Our long-context part must cite it first; ours differs only by the cache and by bits as the unit. |
| **MultiAlloc**, 2610.18642v1 | Per-layer and per-token cache bits with calibration **for each task**: it reports a "stable layer-precision backbone" with "task-dependent variations". This disagrees in part with KVTuner. Neither looks at languages. |
| **KVmix**, 2506.08018v3 | Per-layer cache bits by gradient norms. A cheap baseline for the cure. |
| Zhang, 2611.30027v3 | One length curve for a 4-bit cache: KL 0.0093 at 2K tokens, 0.0113 at 16K, Llama-3.1-8B, English. Growth with length is known to be small there. |

### Facts to keep in mind when writing

1. **ONERULER compares languages at an equal number of *tokens*, not at equal text** (their choice (2); the other setting is in their appendix D, rank agreement tau = 0.82). A language with more tokens per character therefore sees *less text*. "Polish is first, English sixth" (88 % and 83.9 %) is the mean of six models at 64K and 128K. It is not a statement about the small models we run; for Qwen2.5-7B and Llama-3.1-8B they report mixed-language answers "almost exclusively for Polish".
2. **Two views exist on layer plans:** independent of the prompt (KVTuner) or partly dependent on the task (MultiAlloc). Transfer from English to Slavic languages is a direct test between them. Either outcome is publishable.
3. **Nobody we found** asks whether a cache plan chosen on English holds for another language, or measures a quantized cache by language against length. Search of today: 4 web searches and 4 arXiv API queries. A search cannot prove absence; "first" stays forbidden.
4. For KVTuner the sentence "independent of input prompts" must be quoted with its scope: two data sets, three models, error of the attention output, not of the final prediction. Their searched plans were also tested on 20 LongBench data sets with one averaged score; LongBench has English and Chinese tasks, so "no analysis by language" is the safe wording, not "English only".

Not verified: the other appendices of the six works; PM-KVQ (Liu et al., 2026), named by MultiAlloc as another layer-wise method, was not opened.

## Novelty check of 2026-12-23: do languages suffer alike from compressed weights and a compressed cache?

**No work found that compares the two by language.** 6 web searches, 10 arXiv API queries; a search cannot prove absence, "first" stays forbidden.

| work | opened | what it has | what it lacks | against us |
|---|---|---|---|---|
| UniComp, 2602.09130v6 (28 Aug 2026) | multilingual part, appendix B.2, tables 10, 11, 14 | 8 ways to compress **weights** (pruning, quantization, distillation), Llama-3.1-8B and Qwen-2.5-7B, Global-MMLU-Lite by language | the cache; no comparison of language orders between methods | "no consistent additional degradation on low-resource languages" |
| KV Pareto, 2512.01953 (Dec 2025) | word search in the full text | weights and cache together | no language, no "multilingual" | |
| Mekala et al., 2505.20276v3 | word search | 26 languages, several weight formats | the cache | which group loses most changes with the weight format |
| 2610.18343 (Oct 2026) | abstract and search summary today; full-text word search on 22.12 | GPTQ and AWQ, Bavarian, German, English | the cache | GPTQ and AWQ disagree on which language loses more |
| Estimating Silenced Tokens, 2611.29536 (Nov 2026) | word search | quantized output layer silences mostly non-Latin tokens | the cache; Slavic pairs | a mechanism for weights only; our weight test leaves the output head untouched |

"Equal Tokens, Unequal Losses" (OpenReview): opened later on 23.12, see the end of this file.

## Quick check of 2026-12-23: adapted model against its base under quantization

Two more web searches. No work found that compares several adapted models with their bases under quantization by language; the nearest stay Marie & Fujita (2508.20893) and 2610.18343, one adapted model each, both for weights. A search cannot prove absence. A workshop paper on biomedical encoders reports that specialised checkpoints are more robust to quantization noise (seen only in a search summary, not opened).

## "Equal Tokens, Unequal Losses" (OpenReview 57mHZnnuEe, ARR October 2026, anonymous), 2026-12-23

**Source of these notes:** the owner opened the paper, the coordinator read it (18 pages) and sent a summary. The coordinator checked all four numbers against the PDF on 23.12, 21:35; the first three are shares of the benefit of the passage, not accuracy. Paper agent has not seen the text.

- **Measured:** token *eviction* only (SnapKV, TOVA, StreamingLLM, Knorm, ChunkKV, KVzip). No quantization, no bits, no weights, no adapted models. Belebele, 16 passages, 5 models of 4-12B. Languages: English, French, Russian, Arabic, Swahili, Hindi, Bengali, Tamil; separately Urdu, Greek, Korean. No Ukrainian, Polish, Czech or Bulgarian.
- **Fixed budget** (half the length of the English document): other languages lose 27.2 points more [20.6, 34.6] of the benefit of the passage. **Equal share** of each document: -0.7 [-6.9, 5.6], but the mean absolute gap stays 10.6.
- **Raw accuracy points:** no larger loss for other languages, +1.8 [-1.1, 4.5]. We see the same on our needle task with q4_0 against f16: Slavic minus English -0.7 [-6.9, +5.4] (one model).
- **How we differ:** there the gap follows the share of tokens that is kept; in our setting every token is kept, and a gap per token still remains, +0.21 bit [+0.12, +0.30] on average over seven languages (19 models). For Ukrainian alone the registered test (12 models) is inconclusive, +0.14 [-0.01, +0.30]; all 19 models give +0.17 [+0.07, +0.28], a description on a pool chosen after the data. Their limitations say that they cannot tell whether languages differ beyond the token count: this is the best bridge to our work.
- **Advice that adds to theirs:** they ask for a budget given as a share; an equal number of *bits* does not give an equal loss either.
- **Terms:** use "fertility" and "parity" as they do. Fertility: how many tokens a language needs per unit of text. Parity: tokens of the version in this language divided by tokens of the English version; depends on the tokenizer, after Petrov et al. 2023. Retention: share of the document's tokens kept in the cache. (Paraphrase by the coordinator from the PDF.) Our token part is one half of log2 of parity.
- **"The Pitfalls of KV Cache Compression"** (ACL 2026, 2026.acl-long.1926) is already in `references.bib` and checked. It is about eviction and instructions in one prompt, not languages. Worth one clause, not a row.
