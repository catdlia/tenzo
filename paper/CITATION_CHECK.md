# Citation check, 2026-12-21

Every entry cited in `latex/main.tex` was opened (arXiv, ACL Anthology, PMLR, proceedings PDF, Crossref, GitHub, Hugging Face) and compared by title, authors and year.
"match" means title, author list and year agree with the page.

- `alexandrov-etal-2024-bggpt`: page opened: match
- `alexandrov-etal-2025-mamaylm`: page opened: match
- `andreiace-2026-llamacpp21297`: GitHub discussion opened: title, handle andrei-ace, 2 Apr 2026
- `ashkboos-etal-2024-quarot`: NeurIPS 2024 PDF first page read; **page numbers and DOI not checked** (Crossref did not answer)
- `bandarkar-etal-2024-belebele`: added; page opened: match
- `barrault-etal-2019-findings`: added (the NTREX README asks for it); BibTeX taken from the ACL Anthology record W19-5301; PDF not opened
- `ben-allal-etal-2025-smollm2`: Crossref (COLM 2025, 3316-3346): match; the arXiv version has a slightly different subtitle
- `borgersen-goodwin-2025-kquant`: arXiv page and Crossref (AI XLII, 106-115): match
- `chen-etal-2026-kvcore`: page opened: match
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
