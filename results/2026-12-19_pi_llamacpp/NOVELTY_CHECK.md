# Novelty Check — KV-Cache Quantization × Languages & Slavic Adaptations (`2026-12-18`)

- **Target paper:** *KV-cache quantization is not language-neutral* (SlavicNLP 2027 @ EACL 2027; submission deadline `2027-01-09`).
- **Date of check:** `2026-12-18` (repeating and expanding the `2026-11-25` baseline check).
- **Platforms covered:** arXiv (web + direct `/abs/` verification), ACL Anthology (web + direct metadata verification), OpenReview (web search + `api2.openreview.net`), GitHub `ggml-org/llama.cpp` (Issues/PR API + direct `/discussions/` text extraction), OpenAlex API, and HuggingFace Hub API/blog.

---

## 1. Search Log

| # | Platform / Tool | Query | Key Hits / Verification |
|---|---|---|---|
| 1 | arXiv (web + `/abs/`) | `"KV cache" quantization multilingual OR "cross-lingual" OR "non-English" site:arxiv.org` | `2508.20893` (MT weight PTQ), `2610.19605` (PN-Mix), `2609.32610` (KV-Lingo). No KV-cache quantization × multilingual disparity paper. |
| 2 | arXiv (web + `/abs/`) | `site:arxiv.org "KV cache" "quantization" ("multilingual" OR "languages" OR "tokenization" OR "cross-lingual") 2026` | `2607.28979` (heterogeneous KV translation), `2609.32610`, `2610.03027` (TaSQ), `2608.04074` (attention-preserving VQ), `2610.39853` (dLLM KVQ). |
| 3 | ACL Anthology + OpenReview (web) | `"KV cache" quantization multilingual site:aclanthology.org OR site:openreview.net` | `2026.acl-long.326` (MixKVQ, long-CoT), `2602.05929` (KV-CoRE, via search), `openreview.net/forum?id=byJQ7BNyPd` / `arXiv:2611.30027`, `openreview.net/forum?id=lOAjZwcSJk` / `arXiv:2606.03458` (KVarN), `openreview.net/forum?id=bTpo0VxebI` (*Does Quantization Affect Multilingual Reasoning Behavior?*). |
| 4 | ACL Anthology (web + page fetch) | `"KV cache" OR "KV-cache" "quantization" ("multilingual" OR "Ukrainian" OR "Slavic" OR "parallel corpus" OR "FLORES") site:aclanthology.org` | Zero direct hits combining KV-cache quantization with Slavic/parallel corpora; surfaced `2025.acl-long.631` (outlier tokens tracing), `2025.coling-main.158` (AsymKV), `2025.findings-naacl.371` (Italian vocabulary adaptation), `2025.unlp-1.14` (Kobza), `2026.unlp-1.14` (Ukrainian LLM adaptation). |
| 5 | OpenReview + Web | `"KV cache" "token fertility"` / `"Equal Tokens, Unequal Losses"` | Found anonymous ACL ARR Oct 2026 submission `#9596`: `https://openreview.net/forum?id=57mHZnnuEe` (*Equal Tokens, Unequal Losses: Fixed KV-Cache Budgets Penalize High-Fertility Languages*). Primary page/API returned HTTP 403 / JS browser verification (`Verifying your browser`); marked `[не перевірено напряму з PDF]`. Studies **KV-cache eviction**, not quantization. |
| 6 | OpenAlex API | `KV cache quantization multilingual`; `KV-cache compression cross-lingual language`; `multilingual post-training quantization 2026`; `KV cache llama.cpp quantization` | Surfaced `arXiv:2612.18774` (*The Language Energy Tax*, 11 Dec 2026, Ruf & Detyniecki), `arXiv:2611.30027` (4-bit KV decoding on Hopper GPUs, Nov/Dec 2026), `arXiv:2606.03458` (KVarN). |
| 7 | arXiv / ACL (web + page fetch) | `("multilingual" OR "cross-lingual" OR "low-resource languages") ("quantization" OR "quantized") ("2026" OR "November 2026" OR "December 2026" OR "EMNLP 2026" OR "ACL 2026")` | Surfaced `2026.findings-aacl.9` (*Multilinguality after Quantization*, Nov 2026, Waskito et al. — weight PTQ), `2026.eacl-long.223` (*Calibrating Beyond English*, EACL 2026 — supersedes `arXiv:2601.18306` preprint), `arXiv:2608.09941` (*The Multilingual Quantization Tax*, Jun 2026, Soualhi — 4-bit weights on Gemma 4 / Qwen 3.5). |
| 8 | GitHub `ggml-org/llama.cpp` (Issues API + Discussions) | API queries `ctk OR ctv OR cache-type-k OR cache-type-v` + `multilingual/language/perplexity`; web search on `/discussions/` | Directly read `#21297` (`2026-04-02`, Qwen2.5 `q4_0/q4_1 K` PPL collapse, informal 6-name Korean transliteration sanity check), `#20969` (`2026-03-25`, `Qwen2.5-1.5B` K/V norm disparity `778.6` vs `4.3` = `182×`, GPU `-ctk/-ctv` memory vs decode speed), `#5932`, `#20035`. No systematic parallel-text multilingual evaluation of `-ctk/-ctv` and no Raspberry Pi CPU speed/memory grid. |
| 9 | HuggingFace + arXiv + ACL Anthology | `"MamayLM" "BgGPT" Gemma-2-9B tokenizer technical report paper` + HF API tree/config inspection | Verified `BgGPT 1.0` (`arXiv:2412.10893` + `2024.findings-emnlp.1000`), `MamayLM` (HF blog 2025-04-23 + `INSAIT-Institute/MamayLM-Gemma-2-9B-IT-v0.1`). Confirmed both keep the exact `Gemma-2` tokenizer (`vocab_size=256000`, `GemmaTokenizer`, `added_tokens_decoder=249`) without vocabulary extension. |

---

## 2. Closest Prior Works & Distinctions

1. **`KV-CoRE` (`arXiv:2602.05929v2`, Feb 2026 — verified directly):**
   - *What it does:* SVD-based low-rank compressibility (`Normalized Effective Rank`) of KV caches across 5 English domains and 16 languages (multilingual split of VisR-Bench QA). Finds cross-lingual rank variation exceeds cross-domain variation and low-resource languages show rank collapse.
   - *Difference:* Measures **low-rank (SVD) compressibility**, NOT **KV-cache quantization** (`f16`/`q8_0`/`q4_0` or ternary); does not evaluate on content-matched **parallel texts** (`FLORES`/`NTREX`), Ukrainian/Slavic focus, or real `-ctk/-ctv` runtime speed/RSS.
2. **`Equal Tokens, Unequal Losses: Fixed KV-Cache Budgets Penalize High-Fertility Languages` (`https://openreview.net/forum?id=57mHZnnuEe`, ACL ARR Oct 2026 anonymous #9596 — `[не перевірено напряму з PDF: OpenReview 403/browser-check]`):**
   - *What it reportedly does (search snippets only):* Evaluates **KV-cache eviction** under fixed token budgets vs proportional retention-matched budgets across languages, showing higher-fertility languages lose more semantic passage content under fixed-token caps.
   - *Difference & policy note:* Targets **token eviction** rather than **KV-cache bit-width quantization** or mixed-precision recent-token windows (`-ctk/-ctv`, ternary KV), and does not evaluate parallel perplexity/BPB or edge CPU speed/memory. Submitted Oct 2026 (`< 3 months` before `2027-01-09` → contemporaneous under ACL policies), and primary PDF must be checked manually by the human authors (e.g., in an authenticated browser) before citing.
3. **`ggml-org/llama.cpp` Discussions `#21297` & `#20969` (Mar–Apr 2026 — verified directly):**
   - *What they show:* Informal community findings on `Qwen2.5` (`q4_0` K collapse in English PPL; `182×` K/V norm ratio on `Qwen2.5-1.5B`; one 6-name Korean transliteration sanity check in `#21297`; `-ctk/-ctv` memory vs GPU decode latency in `#20969`).
   - *Difference:* Not a peer-reviewed or controlled multilingual study across parallel corpora or ARM edge CPUs.
4. **2026 Multilingual Weight-Quantization & Tokenization Cost Works (all verified directly except OpenReview `bTpo0VxebI`):**
   - `2026.eacl-long.223` (*Calibrating Beyond English*, EACL 2026), `2026.findings-aacl.9` (*Multilinguality after Quantization*, Nov 2026), `arXiv:2608.11786` (*Language-Conditional Dequantization*, Aug 2026), `arXiv:2608.09941` (*The Multilingual Quantization Tax*, Jun 2026) → all study **model weights** (GPTQ/AWQ/4-bit/3-bit PTQ), not KV-cache quantization.
   - `arXiv:2612.18774` (*The Language Energy Tax*, Dec 2026), `arXiv:2608.09046` (*Measuring the Tokenization Premium*, Aug 2026), `arXiv:2605.14890v2` (*Ukrainian Legal Text Fertility*, May 2026) → quantify inference energy/token/cost taxes from tokenizer fertility, without KV-cache quantization.
5. **MamayLM & BgGPT (verified via primary technical report, EMNLP 2024 paper, HF blog, and HF configs):**
   - **BgGPT 1.0** (`arXiv:2412.10893`) adapts `Gemma-2-9B` & `27B` via continual pretraining (>100B BG+EN tokens) + **Branch-and-Merge** (`2024.findings-emnlp.1000`), explicitly stating it **avoids vocabulary extension** (`vocab_size=256000`, `GemmaTokenizer`, `added_tokens_decoder=249`).
   - **MamayLM** (`INSAIT-Institute/MamayLM-Gemma-2-9B-IT-v0.1`, HF blog `2025-04-23`) adapts `Gemma-2-9B` via 75B UK+EN CPT + model merging (Branch-and-Merge / Layer Swapping) + synthetic/translated SFT, also keeping the **exact unchanged Gemma-2 tokenizer** (`vocab_size=256000`, `GemmaTokenizer`, `added_tokens_decoder=249`).

---

## 3. Novelty Verdict

- **Пряма попередня робота:** **ЧАСТКОВО** (суворо **НІ** щодо прямого аналога, і **ЧАСТКОВО** через дві суміжні роботи на боці KV-кешу):
  1. **Немає** жодної виявленої публікації чи препринту на arXiv, ACL Anthology, OpenReview або у `ggml-org/llama.cpp`, які вимірюють деградацію якості саме **квантизації KV-кешу** (`f16` / `q8_0` / `q4_0` / низькобітна чи тернарна квантизація) **між мовами на паралельних текстах** (`FLORES`/`NTREX`) або систематично оцінюють `-ctk/-ctv` `llama.cpp` для неанглійських мов та edge-CPU.
  2. Водночас існують **дві близькі суміжні роботи** на боці KV-кешу, які обовʼязково треба цитувати й чітко розмежовувати у Related Work:
     - **`KV-CoRE` (`arXiv:2602.05929`)** — показує, що міжмовна варіація стисливості KV-кешу перевищує міждоменну, але для **SVD low-rank стиснення**, без паралельних текстів і без квантизації;
     - **`Equal Tokens, Unequal Losses` (`openreview.net/forum?id=57mHZnnuEe`, ACL ARR Oct 2026, `[не перевірено напряму з PDF]`)** — робить структурно подібний аргумент про нерівність через **токенну фертильність** та фіксований токенний бюджет KV-кешу, але для **eviction (викидання токенів)**, а не квантизації бітності KV-векторів. (Подано у жовтні 2026, `< 3 міс.` до дедлайну `9 січня 2027` — contemporaneous за правилами ACL).
