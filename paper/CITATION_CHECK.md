# Citation check, 2026-12-21

Every entry cited in `latex/main.tex` was opened (arXiv, ACL Anthology, PMLR, proceedings PDF, Crossref, GitHub, Hugging Face) and compared by title, authors and year.
"match" means title, author list and year agree with the page.

- `alexandrov-etal-2024-bggpt`: page opened: match
- `alexandrov-etal-2025-mamaylm`: page opened: match; **v0.1 on Gemma-2-9B only** (24.12)
- `yukhymenko-etal-2025-mamaylm1`: added 24.12 for MamayLM v1.0 on Gemma 3 (4B, 12B); title, authors, year from the citation at the end of the post; the month is that of the Space (created 2025-09-22)
- `insait-2026-bggpt3`: added 24.12 for BgGPT 3.0 on Gemma 3 (4B, 12B, 27B); post linked from the model card, dated 2026-03-24, no personal authors named; `alexandrov-etal-2024-bggpt` covers Gemma-2 (9B, 27B) only
- `cislabs-2026-mlquantbench`: README opened again 24.12, last commit still 2.12: the effect of the FP8 cache is given separately, on already quantized weights, KL on the model's own answers; wording in both drafts corrected
- `iakovenko-dupont-2025-comparing`: PDF opened 24.12: token counts normalized by the English count of the same text, confirmed
- `andreiace-2026-llamacpp21297`: GitHub discussion opened: title, handle andrei-ace, 2 Apr 2026
- `ashkboos-etal-2024-quarot`: NeurIPS 2024 PDF first page read; **page numbers and DOI not checked** (Crossref did not answer)
- `bandarkar-etal-2024-belebele`: added; page opened: match
- `barrault-etal-2019-findings`: added (the NTREX README asks for it); BibTeX taken from the ACL Anthology record W19-5301; PDF not opened
- `ben-allal-etal-2025-smollm2`: Crossref (COLM 2025, 3316-3346): match; the arXiv version has a slightly different subtitle
- `borgersen-goodwin-2025-kquant`: arXiv page and Crossref (AI XLII, 106-115): match
- `chen-etal-2026-kvcore`: page opened: match; "English hardest" is our reading of table 1 and figure 5, not a quotation
- `chen-etal-2026-pitfalls`: Anthology 2026.acl-long.1926 metadata read: authors, pages, DOI match
- `chimoto-etal-2026-calibrating`: page opened: match
- `federmann-etal-2022-ntrex`: page opened: match
- `gemma-team-2024-gemma2`: arXiv page: title, first five and last author match; full list not compared
- `gemma-team-2025-gemma3`: added; page opened: match; long list cut with "and others"
- `grattafiori-etal-2024-llama3`: added; title, first five authors, v1 date read; list cut with "and others"
- `hooper-etal-2024-kvquant`: NeurIPS 2024 PDF and Crossref: match
- `jiang-etal-2023-mistral`: added; page opened: match; long list cut with "and others"
- `kaushal-etal-2025-spectra`: title corrected to the ICLR 2025 PDF ("Pretraining Ternary Language Models"); PDF first page read
- `li-etal-2025-kvtuner`: PMLR v267 page read: authors, order, pages match (arXiv lists two authors in another order)
- `liu-etal-2024-kivi`: page opened: match
- `ma-etal-2025-bitnet2b4t`: page opened: match
- `marchisio-etal-2024-quantization`: page opened: match
- `marie-fujita-2025-uneven`: page opened: match
- `martins-etal-2025-eurollm`: arXiv page and Crossref (Procedia CS 255, 53-62): match
- `martins-etal-2025-eurollm9b`: added; page opened: match; long list cut with "and others"
- `nllb-team-2022-flores200`: arXiv page: title, first five and last author, year match; the full list of 39 was not compared name by name
- `olmo-team-2024-olmo2`: added; page opened: match; long list cut with "and others"
- `paniv-etal-2026-ukrainian`: page opened: match
- `petrov-etal-2023-tokenizers`: NeurIPS 2023 PDF and Crossref: match
- `qwen-2025-qwen25`: arXiv page: title, first five and last author match; v1 is Dec 2024, latest version Jan 2025; full list not compared
- `saxena-roy-2025-kvlinc`: page opened: match
- `shah-kukkala-2026-local`: arXiv 2612.03029v1, abstract page opened: match; PDF read in full with appendices (66 pages) on 2026-12-22
- `soualhi-2026-quanttax`: arXiv page: match; the page gives 21 Jun 2026 although the number starts with 2608
- `su-etal-2025-accurate`: page opened: match
- `thomas-2026-lcd`: page opened: match
- `waskito-etal-2026-multilinguality`: Anthology page: match; the page itself prints the DOI without "/v1/"
- `yang-etal-2025-qwen3`: added; page opened: match; long list cut with "and others"
- `zandieh-etal-2026-turboquant`: ICLR 2026 PDF first page read; **proceedings page numbers not checked**
- `zhang-etal-2024-cq`: NeurIPS 2024 PDF and Crossref: match; the PDF prints the authors in another layout order

## Not cited because it could not be opened

- "Equal Tokens, Unequal Losses: Fixed KV-Cache Budgets Penalize High-Fertility Languages", openreview.net/forum?id=57mHZnnuEe: the forum and PDF pages return a browser check. **Owner: open it signed in, check title, authors, year and abstract, then add an entry and replace the red mark in Section 2.** The text states the difference between eviction and quantization without attributing any result to that paper.

## Fixed but not cited

- llama.cpp discussion #20969: the author handle on the page is `kth8`, not `dentity007`; key and author corrected in `references.bib`.
- Entries of `references.bib` that `main.tex` does not cite were not re-checked.

## Software facts

- Pull request #21038 "llama : rotate activations for better quantization": page opened, shown as merged on 1 Apr 2026.

## Update 2026-12-23

- "Equal Tokens, Unequal Losses" (57mHZnnuEe): opened by the owner. **Anonymous manuscript under review:** just before submission check again whether it has authors, a venue or a new title; until then cite as anonymous, 2026. Numbers were passed on by the coordinator and need a check against the PDF. The file must not go into the repository.

## Update 2026-12-24: every claim of `related_short.md` and `outline_4.md` opened again

Read by helper agents from the arXiv or Anthology files, a sample of fragments and numbers found again in the texts by the paper agent. "Points" are percentage points.

| work | our claim | where | verdict |
|---|---|---|---|
| Marchisio et al. | EMNLP Findings 2024, pp. 15928-15947 | Anthology page | true |
| | accuracy by language after weight compression | section 3, tables 3-4 | incomplete: two of the settings also quantize activations; also BLEU, language confusion, judges, humans |
| | we differ by "the same text" | sections 3.1-3.2 | **false:** FLORES, translated MMLU, MGSM, Belebele are parallel. The difference is the cache, the measure (KL) and the split |
| | English degrades less than the average of others, two exceptions | table 5 | true; two more exceptions in table A17 |
| | non-Latin scripts hurt most | abstract, table 8 | only on automatic metrics |
| Marie & Fujita | translation, 55 languages, 5 models, 4 and 2 bits | abstract, section 4 | true |
| | an adapted model dropped, no numbers | footnote 11 | true |
| | cache left in higher precision; named as future work | sections 2, 7, 8 | true |
| | more loss outside the official training data | section 1 | stated by the authors, weak in their tables; write "low-resource" |
| Thomas | 3-bit weights, perplexity, one adapter per language | table 1, section 3 | true |
| | "2-4 times" | abstract against table 1 | table 1 gives 1.19-3.23 |
| | texts not parallel | section 4 | true for the perplexity texts only |
| Chimoto et al. | EACL 2026; calibration language of weights; equal tokens | section 3.3 | true |
| | no Slavic languages | section 3.3 (vii) | **inaccurate:** none evaluated, but one mix samples all C4 languages |
| | a mixture is better than English | tables 2-6 | in direction yes; near zero for AWQ and Any4, reversed for BLOOMZ; their best mix contains the target languages. Average column of table 3 does not match its rows: do not quote it |
| Waskito et al. | weights, 2-4 bits, five languages, perplexity on parallel FLORES+ | section 3 | true; on 24.12 only setup and data were opened again, the rest is from the reading of 22.12 |
| KVTuner | ICML 2025; bits per layer; no comparison of languages | tables 5, 7 | true |
| | mean bits 3.25-5.96 | table 5 | **3.17**-5.96 |
| | independent of prompts "and even domains", three models, two sets | Fig. 17 caption | two sets are plotted for two models only |
| KV-CoRE | low rank, no quantization; English highest in six models of seven | table 1 | true |
| | only a rank, no loss | Fig. 5 | **false:** relative perplexity growth for ten languages, one model |
| Mekala et al. | 26 languages, weights, long tasks | section 2 | true; now EMNLP 2025, pp. 9422-9470 |
| | the order of languages depends on the method | Fig. 5a | **our reading, too strong:** shown for resource groups, not for the order; see `against_us.md` |
| 2610.18343 | GPTQ and AWQ; adapted model against its parent; table 11 numbers | table 11, v2 | true, all six numbers |
| | 618 questions | section 3.1 | 206 per language |
| ONERULER | 26 languages, no quantization | section 2 | true |
| | tau 0.82 from appendix D | footnote 9 | it compares rankings of models, not of languages |
| UniComp | 8 ways | abstract | seven; now EMNLP 2026 |
| KV Pareto | weights and cache, no languages | whole text by search | true; now EACL 2026 Industry Track |
| Borgersen & Goodwin | no difference between English and Norwegian | abstract, section 4 | **false:** no difference between importance-matrix languages |
| `ml-quantbench` | KL on different texts only | README, "Human reference text" | **incomplete, corrected later on 24.12:** also extra NLL on the same 60 WMT24++ documents in 30 languages, for weights and for weights with an FP8 cache; not for the cache alone |
| Iakovenko & Dupont | ESANN 2025, pp. 663-668, 10.14428/esann/2025.es2025-190 | full text, Crossref record | new, read in full: 4-bit weights, 9 languages with Ukrainian, perplexity on FLORES+ divided by the English token count; English loses least in 10 of 12 settings |
| Quechua study | the losses with English calibration | manuscript, FLORES table | true for values of late layers only |
| "Equal Tokens, Unequal Losses" | all | OpenReview | **not opened** (browser check); numbers come from the owner's copy |

**Publication status.** No venue found for Marie & Fujita, Thomas, KV-CoRE (OpenReview lists a withdrawn ICLR 2026 submission, which is not a venue) and 2610.18343: stay arXiv entries. DBLP refused automated access. No public version of "Equal Tokens, Unequal Losses" and no authors found.

**Fresh works (`fresh_2026-12-24.md`):** PN-Mix moved to its Anthology record (EMNLP 2026, pp. 28819-28841); its Table 6 gives accuracy by language, our notes had called it English only. Added 2612.23549 and two GitHub repositories, not peer reviewed.

**`references.bib`:** Mekala et al. moved to the Anthology record; added UniComp, KV Pareto, John et al. (2610.18343), WMT24++ (2025.findings-acl.634) and an anonymous entry for "Equal Tokens". **Model entries, closed later on 24.12:** Falcon3, Granite 3.3, Phi-4-mini, Salamandra, SmolLM3, TinyLlama, Llama-PLLuM, Qra; also Bielik (journal: Computer Science 26(4), 2025, 131-161), LeoLM, Phi-4, Mistral NeMo. Authors and titles come from the arXiv API, the citation block of the card or the blog page. Granite 3.3 and Qra have no citation on their cards: the entry names the card, and the year of Qra is that of the repository. Page numbers of Bielik come from the arXiv record; Crossref has none.

**Blind round 7 (24.12), PDFs opened, records from the ACL Anthology:**
- `nikolic-etal-2026-displacement`: match. KL against scores: rho -0.72 (Qwen3.6-35B-A3B) and -0.86 (Devstral-Small-2-24B) over all builds, +0.00 and -0.24 near the baseline; the listed Q4_K_M builds are in that near zone in both. The authors say it is not a claim that KL is useless.
- `zheng-etal-2024-breaking`: match. Without replay of the source language its validation loss rises (1.4B: 2.40 to 3.68); replay of 5-30 % prevents it. No compression.
- `liu-niehues-2025-conditions`: match. Forgetting after fine-tuning for translation depends on model size against data size. No compression.
- `borgersen-goodwin-2025-kquant`: PDF read: **Q4_K_S, Q3_K_S, Q2_K_S** (not Q4_K_M, Q6_K, Q8_0), Llama-3.3-70B, MixEval in English and Norwegian; the variable is the language of the importance matrix. Two p values under 0.05 for Q2_K_S in English do not survive their correction. Cited under calibration language.

**Blind round 8 (25.12), found by ds, sorted by agy (`BLIND8_MISSED_CHECK.md`, df43f747); the five cited PDFs opened by paper, records from the ACL Anthology:**
- `pappalardo-2026-silenced`: match. Quantized output head, three open models; silenced tokens appear at 8 bits on large vocabularies, mostly non-Latin on a multilingual one; one small-vocabulary model resists until 3 bits. It counts tokens that cannot be chosen, not loss by language. "Accepted to Findings of EACL 2027" stands in the comments of the arXiv record; replace by the Anthology record when it appears. The paper says GGUF files quantize the output head, so this effect is outside our grid but may be inside our Q4_K_M numbers.
- `ahia-etal-2023-languages`: match. Price and utility of one commercial interface in 22 languages.
- `yamaguchi-etal-2026-mitigating`: match. Source language is English; instruction-tuned 7B and 13B models, unlabelled target text; no compression.
- `ni-etal-2022-original`: match, but about machine translation quality, not about loss under compression; cited only as motivation for the check with English as the translation.
- `foroutan-etal-2026-parity`: match. Parity as an objective of BPE training lowers the Gini coefficient of token costs by up to 89 %.
- Not cited, agy's reasons accepted, not opened by paper: 2608.26175, 2607.29397, 2606.15044, 2508.02256, 2606.05613. Optional, left out for space: 10.1162/tacl.a.599, 10.18653/v1/2025.naacl-short.55.

## 26 December: five wordings questioned by the claims audit (ds, 23545151), read again in the arXiv PDFs

- `cislabs-2026-mlquantbench`: wording completed in both skeletons (NLL on the same 60 documents exists, not for the cache alone); from the repository notes of 24.12, not opened again.
- `marchisio-etal-2024-quantization`: wording widened: also FLORES (SacreBLEU), LLM and reward model as judge, humans; W8A8 settings quantize activations.
- `borgersen-goodwin-2025-kquant`: formats named (Q4_K_S, Q3_K_S, Q2_K_S); matrices in English, Norwegian and Malayalam and "nonsignificant" confirmed in the abstract.
- `chen-etal-2026-kvcore`: English sets are Alpaca, MedAlpaca, CodeAlpaca, WizardCoder, FunctionCall; the other languages come from VisR-Bench, which has no English there: "English from other data sets" confirmed. Table 1: rank, seven models; figure 5: normalized perplexity growth, Qwen3-4B only. Wording made precise.
- `mekala-etal-2025-long-context-quantization`: no change, the sentence already speaks of resource groups (low-resource -4.7 % AWQ-int4, -8.4 % BNB-nf4; high-resource -3.8 % GPTQ-int4, -14 % BNB-nf4).
- `pappalardo-2026-silenced`: no change, "overwhelmingly non-Latin" on the multilingual vocabulary stands in the abstract; on the two English-centric models the losses are mostly Latin.
- `thomas-2026-lcd`: the "2-4x" of the abstract is not used by us.
