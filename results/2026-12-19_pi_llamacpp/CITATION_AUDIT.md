# Аудит цитувань та бібліографії (`paper/references.bib`)

- **Дата аудиту:** `2026-12-18`
- **Перевірені документи (read-only):** [`paper/draft_v1.md`](../../paper/draft_v1.md), [`paper/related_work.md`](../../paper/related_work.md)
- **Вихідний файл BibTeX:** [`paper/references.bib`](../../paper/references.bib) (`57` записів, усі верифіковано за першоджерелами: ACL Anthology, arXiv, NeurIPS, ICML/PMLR, ICLR, JMLR, COLM, Springer/Elsevier DOI, GitHub Discussions, Hugging Face Blog)
- **Політика цілісності EACL 2027:** через автоматичну перевірку бібліографії (`GPTZero`) у [`paper/references.bib`](../../paper/references.bib) включено **лише** записи, чиї автори/назва/рік/ID безпосередньо прочитані з першоджерел. Заблоковані антибот-перевіркою OpenReview записи **виключено** з `.bib` до ручної верифікації авторами.

---

## 1. Аудит усіх цитувань і згаданих робіт у `paper/draft_v1.md`

### 1.1 Плейсхолдери у квадратних дужках (`[...]`)

| Плейсхолдер у `draft_v1.md` | Рядки | Ключ у `references.bib` | Першоджерело і ID | Статус | Зауваження / розбіжності |
|---|---|---|---|---|---|
| `[KIVI]` | L21, L52 | `liu-etal-2024-kivi` | ICML 2024 `PMLR 235:32332--32344`; `arXiv:2402.02750` | **MATCH / UPGRADED** | Верифіковано published-запис ICML 2024 (у `related_work.md` було `[S]`). |
| `[KVQuant]` | L21, L52 | `hooper-etal-2024-kvquant` | NeurIPS 2024 `37:1270--1303`; `doi:10.52202/079017-0040`; `arXiv:2401.18079` | **MATCH / UPGRADED** | Верифіковано published-запис NeurIPS 2024 (у `arXiv/bibtex` стоїть `year=2025` через пізнішу ревізію; NeurIPS proceedings `2024`). |
| `[CQ]` | L21, L52 | `zhang-etal-2024-cq` | NeurIPS 2024 `37:3304--3331`; `doi:10.52202/079017-0109`; `arXiv:2405.03917` | **MATCH / UPGRADED** | Назва *«KV Cache is 1 Bit Per Channel: Efficient Large Language Model Inference with Coupled Quantization»* підтверджує 1 bit/channel (`related_work.md` мало `[S]`). |
| `[KVLinC]` | L21, L52 | `saxena-roy-2025-kvlinc` | `arXiv:2510.05373` (`DOI:10.48550/arXiv.2510.05373`) | **MATCH** | Hadamard rotation + linear correction; назва на arXiv має пробіл перед двокрапкою (`KVLinC : ...`). |
| `[QuaRot]` / `[QuaRot [check]]` | L52 | `ashkboos-etal-2024-quarot` | NeurIPS 2024 `37:100213--100240`; `doi:10.52202/079017-3180`; `arXiv:2404.00456` | **CHECK_RESOLVED** | Анотація `arXiv:2404.00456` прямо підтверджує: *«quantize LLMs end-to-end, including all weights, activations, and KV cache in 4 bits»* через ротацію для усунення outliers. Мітку `` `[check]` `` у LaTeX слід зняти. |
| `[Marchisio et al. 2024]` | L25, L60 | `marchisio-etal-2024-quantization` | Findings of EMNLP 2024 `2024.findings-emnlp.935`; `arXiv:2407.03211` | **UPGRADED_TO_VENUE** | У `related_work.md` уже було EMNLP Findings 2024 без Anthology ID; підтягнуто канонічний Anthology ID `2024.findings-emnlp.935`. |
| `[LCD 2026]` | L25, L61 | `thomas-2026-lcd` | `arXiv:2608.11786` (`DOI:10.48550/arXiv.2608.11786`) | **MATCH** | Nirmal Thomas (2026), *Language-Conditional Dequantization*. |
| `[k-quant study 2025]` | L25, L63 | `borgersen-goodwin-2025-kquant` | Springer LNCS AI 2025 `doi:10.1007/978-3-032-11402-0_8`; `arXiv:2503.03592` | **UPGRADED_TO_VENUE / YEAR_NOTE** | Секція книги AI 2025 (`year=2025`, `pages=106--115`), проте `arXiv:2503.03592v4` оновлено в Jan 2026 (`arxiv/bibtex` видає `2026`). Також у Springer DOI вказано середнє імʼя *Karl Audun Kagnes Borgersen*. Обидва ключові слова `2025` (у ключі `draft_v1.md`) та AI 2025 збігаються. |
| `[Petrov et al. 2023]` | L26, L67 | `petrov-etal-2023-tokenizers` | NeurIPS 2023 `36:36963--36990`; `doi:10.52202/075280-1608`; `arXiv:2305.15425` | **UPGRADED_TO_VENUE** | Підтягнуто офіційний запис NeurIPS 2023 (`PP. 36963--36990`). |
| `[Arnett et al. 2024]` | L26, L67 | `arnett-etal-2024-bit` | SIGUL @ LREC-COLING 2024 (`2024.sigul-1.1`); `arXiv:2403.00686` | **UPGRADED_TO_VENUE** | Підтягнуто офіційний Anthology `.bib` (`2024.sigul-1.1`, pp. `1--9`). |
| `[BitNet b1.58]` | L71 | `ma-etal-2024-bitnet158` | `arXiv:2402.17764` (`DOI:10.48550/arXiv.2402.17764`) | **MATCH** | Shuming Ma et al. (2024), *The Era of 1-bit LLMs*. |
| `[BitNet 2B4T]` | L33, L71 | `ma-etal-2025-bitnet2b4t` | `arXiv:2504.12285` (`DOI:10.48550/arXiv.2504.12285`) | **MATCH** | Shuming Ma et al. (2025), *BitNet b1.58 2B4T Technical Report*. |
| `[BitNet a4.8]` | L53 | `wang-etal-2024-bitneta48` | `arXiv:2411.04965` (`DOI:10.48550/arXiv.2411.04965`) | **MATCH** | Hongyu Wang, Shuming Ma, Furu Wei (2024). |
| `[KV-CoRE]` | L56 | `chen-etal-2026-kvcore` | `arXiv:2602.05929` (`DOI:10.48550/arXiv.2602.05929`) | **MATCH** | Jian Chen et al. (2026). |
| `[Pitfalls of KV compression]` | L57 | `chen-etal-2026-pitfalls` | ACL 2026 Long (`2026.acl-long.1926`); `arXiv:2510.00231` | **UPGRADED_TO_VENUE** | У `related_work.md` фігурувало як препринт `arXiv:2510.00231v2`; виявлено офіційну публікацію в **ACL 2026 Long Papers** (`pages=41530--41553`). |
| `[Uneven impact of PTQ in MT]` | L60 | `marie-fujita-2025-uneven` | `arXiv:2508.20893` (`DOI:10.48550/arXiv.2508.20893`) | **MATCH** | Benjamin Marie & Atsushi Fujita (2025). |
| `[Calibrating beyond English]` | L62 | `chimoto-etal-2026-calibrating` | EACL 2026 Long (`2026.eacl-long.223`); `arXiv:2601.18306` | **MATCH (MINOR AUTHOR DIFF)** | В Anthology `.bib` третій автор вказаний як `Bassett, Bruce` (на arXiv — `Bruce A. Bassett`). Використано канонічний EACL 2026 Anthology запис. |
| `[Spectra/TriLM]` | L71 | `kaushal-etal-2025-spectra` | ICLR 2025 `pp. 40478--40525`; `arXiv:2407.12327` | **UPGRADED_TO_VENUE (TITLE DIFF)** | Офіційна публікація ICLR 2025 має назву без префікса *Spectra:* (*«Surprising Effectiveness of pretraining Ternary Language Model at Scale»*). |
| `[bitnet.cpp]` | L71 (текстом L252, L308, L312) | `wang-etal-2025-bitnetcpp` | ACL 2025 Long (`2025.acl-long.457`); `arXiv:2502.11880` | **UPGRADED_TO_VENUE** | Підтягнуто канонічний ACL 2025 Anthology `.bib` (`pages=9305--9322`). У L252/L308/L312 для `bitnet.cpp` варто додати `\citet`/`\citep`. |
| `[LUT signed-digit KV 2026]` | L72 | `duan-etal-2026-lutkv` | `arXiv:2608.03229` (`DOI:10.48550/arXiv.2608.03229`) | **MATCH** | Ziang Duan et al. (2026). |

### 1.2 Роботи, моделі й бенчмарки, згадані в `paper/draft_v1.md` без дужок `[...]`

| Назва в `draft_v1.md` | Рядки (приклади) | Ключ у `references.bib` | Першоджерело і ID | Статус | Зауваження |
|---|---|---|---|---|---|
| `FLORES-200` | L7, L120, L170, L172 | `nllb-team-2022-flores200` | `arXiv:2207.04672`; *Nature* 2024 `doi:10.1038/s41586-024-07335-x` | **NEEDS_CITE_BRACKET** | У `draft_v1.md` не вистачає цитування. Використано `arXiv:2207.04672` зі збереженим `{NLLB Team}` + приміткою про *Nature* 2024 (бо CrossRef DOI `nature` породив дефектний рядок `author={ and Costa-jussà...}` без консорціуму). |
| `NTREX-128` | L7, L124, L171 | `federmann-etal-2022-ntrex` | ACL Anthology `2022.sumeval-1.4` (`doi:10.18653/v1/2022.sumeval-1.4`) | **NEEDS_CITE_BRACKET** | Federmann, Kocmi, Xin (2022), SumEval Workshop. Варто додати `\citep` у LaTeX. |
| `EuroLLM-1.7B` | L7, L33, L82 | `martins-etal-2025-eurollm` | *Procedia Computer Science* 2025 `255:53--62` (`doi:10.1016/j.procs.2025.02.260`); `arXiv:2409.16235` | **NEEDS_CITE_BRACKET** | Martins et al. (2025). Варто цитувати при першій згадці в `Method`. |
| `Qwen2.5-1.5B` / `Qwen2.5` | L7, L33, L82 | `qwen-2025-qwen25` | `arXiv:2412.15115` (`DOI:10.48550/arXiv.2412.15115`) | **NEEDS_CITE_BRACKET** | `arXiv/bibtex` містить `year=2025` (v2 Jan 2025; v1 Dec 2024). |
| `SmolLM2-1.7B` / `SmolLM2` | L82, L85, L217, L290 | `ben-allal-etal-2025-smollm2` | COLM 2025 `doi:10.52202/087201-0130`; `arXiv:2502.02737` | **NEEDS_CITE_BRACKET** | Офіційна публікація COLM 2025 (`pp. 3316--3346`). Виправлено регістр `Ben Allal` (у CrossRef було `Ben allal`). |
| `TWN` | L94 | `li-etal-2022-twn` | `arXiv:1605.04711` (`DOI:10.48550/arXiv.1605.04711`) | **NEEDS_CITE_BRACKET / YEAR_NOTE** | Назва *Ternary Weight Networks*: `v1` подано `2016-05-16`, але `v3` (`2022-11-20`) змінив список авторів, тому `arxiv.org/bibtex/1605.04711` видає `year=2022`. Залишено канонічний `year=2022` з приміткою в коментарі `.bib`. |
| `WikiText-2` | L22 | `merity-etal-2016-wikitext` | `arXiv:1609.07843` (`DOI:10.48550/arXiv.1609.07843`) | **NEEDS_CITE_BRACKET** | Представлено в ICLR 2017 (*Pointer Sentinel Mixture Models*); сторінку OpenReview `Byj72udxe` заблоковано, використано перевірений запис arXiv 2016. |
| `C4` | L22 | `raffel-etal-2020-t5` | JMLR 2020 `21(140):1--67`; `arXiv:1910.10683` | **NEEDS_CITE_BRACKET** | Raffel et al. (2020), JMLR (T5). |
| `LongBench` | L22 | `bai-etal-2024-longbench` | ACL 2024 Long `2024.acl-long.172`; `arXiv:2308.14508` | **NEEDS_CITE_BRACKET** | Підтягнуто ACL 2024 Anthology `.bib`. |
| `OneRuler` | L157 (`TODO`) | `kim-etal-2025-oneruler` | COLM 2025 `doi:10.52202/087201-0119`; `arXiv:2503.01996` | **MATCH / UPGRADED** | Також є в `related_work.md`. Офіційно опубліковано в COLM 2025 (`pp. 3043--3071`). |

---

## 2. Аудит додаткових джерел із `paper/related_work.md`

| Згадка в `related_work.md` | Ключ у `references.bib` | Першоджерело і ID | Статус | Розбіжності / коментар |
|---|---|---|---|---|
| Waskito et al., `2026.findings-aacl.9` | `waskito-etal-2026-multilinguality` | ACL Anthology `2026.findings-aacl.9` (`doi:10.18653/2026.findings-aacl.9`) | **MATCH** | Підтверджено нестандартний Anthology DOI **без** `/v1/` (`10.18653/2026.findings-aacl.9`, точно як у `related_work.md`). |
| Soualhi, `arXiv:2608.09941` | `soualhi-2026-quanttax` | `arXiv:2608.09941` | **MATCH** | Заголовок, автор, рік збігаються (примітка: `related_work.md` пише `Jun 2026` при ID `2608.*`; залишено arXiv `year=2026`). |
| *Equal Tokens, Unequal Losses*, `openreview:57mHZnnuEe` | **ВИКЛЮЧЕНО** | `https://openreview.net/forum?id=57mHZnnuEe` | **BLOCKED / EXCLUDED** | Антибот-перевірка OpenReview (`B1`: редірект на `/challenge`). Авторів, точних методів та метаданих із PDF/API не перевірено; у `.bib` **не включено**, щоб не порушити політику EACL 2027. |
| *Does Quantization Affect Multilingual Reasoning Behavior?*, `openreview:bTpo0VxebI` | **ВИКЛЮЧЕНО** | `https://openreview.net/forum?id=bTpo0VxebI` | **BLOCKED / EXCLUDED** | Антибот-перевірка OpenReview; автори та метадані не перевірені з першоджерела; **не включено** в `.bib`. |
| `ggml-org/llama.cpp` Discussions `#21297` і `#20969` | `andreiace-2026-llamacpp21297`, `dentity007-2026-llamacpp20969` | GitHub Discussions `#21297` (`2026-04-02`), `#20969` (`2026-03-25`) | **MATCH** | Безпосередньо перевірено заголовки, дати й ніки авторів (`andrei-ace`, `dentity007`) на HTML-сторінках GitHub. |
| Roy, Roy, Patel, `arXiv:2608.09046` | `roy-etal-2026-tokenization` | `arXiv:2608.09046` | **MATCH** | Точний збіг. |
| Ruf & Detyniecki, `arXiv:2612.18774` | `ruf-detyniecki-2026-energy` | `arXiv:2612.18774` | **MATCH** | Точний збіг. |
| Ovcharov, `arXiv:2605.14890v2` | `ovcharov-2026-ukrainian` | `arXiv:2605.14890` | **MATCH** | Точний збіг. |
| `[S] AQUA-KV` | `shutova-etal-2025-aquakv` | ICML 2025 `PMLR 267:55451--55473`; `arXiv:2501.19392` | **UPGRADED + BUGFIXED** | Верифіковано ICML 2025. У PMLR BibTeX помилково переставлено імʼя `Nikita, Surkov` — виправлено на `Surkov, Nikita` за першоджерелом `arXiv:2501.19392`. |
| `[S] AnTKV` | `li-etal-2025-antkv` | `arXiv:2506.19505` | **MATCH / RESOLVED** | Zeyu Li et al. (2025), повна назва верифікована на `arxiv.org/abs/2506.19505`. |
| `[S] GSRQ` | `kim-etal-2026-gsrq` | `arXiv:2607.01065` | **MATCH / RESOLVED** | Soosung Kim et al. (2026), повна назва верифікована на `arxiv.org/abs/2607.01065`. |
| `[S] E8 lattice key quantization` | `nedelkoski-etal-2026-e8kv` | `arXiv:2610.15384` | **MATCH / RESOLVED** | Sasho Nedelkoski et al. (2026), *E8 Lattice Key Quantization for Low-Bit KV-Cache Compression* — верифіковано на `arxiv.org/abs/2610.15384`. |
| Su et al., `2025.acl-long.631` | `su-etal-2025-accurate` | ACL 2025 Long `2025.acl-long.631` | **MATCH** | Точний збіг. |
| Tao et al., `2025.coling-main.158` (`AsymKV`) | `tao-etal-2025-asymkv` | COLING 2025 `2025.coling-main.158` | **MATCH** | У COLING Anthology `.bib` відсутнє поле `doi` (є `url`), збережено точний Anthology-запис. |
| Li et al., `arXiv:2502.04420` (`KVTuner`) | `li-etal-2025-kvtuner` | ICML 2025 `PMLR 267:36451--36485`; `arXiv:2502.04420` | **UPGRADED_TO_VENUE** | У `related_work.md` було як arXiv; оновлено до **ICML 2025** (`PMLR 267`). |
| Zandieh et al., `arXiv:2504.19874` (`TurboQuant`) | `zandieh-etal-2026-turboquant` | ICLR 2026 `pp. 56418--56439`; `arXiv:2504.19874` | **UPGRADED_TO_VENUE** | У `related_work.md` було `Apr 2025` arXiv; оновлено до офіційної публікації **ICLR 2026**. |
| Zhou et al., `2025.findings-emnlp.426` (`DynamicKV`) | `zhou-etal-2025-dynamickv` | EMNLP Findings 2025 `2025.findings-emnlp.426`; `arXiv:2412.14838` | **MATCH** | Точний збіг. |
| Zhang et al., `2026.acl-long.326` (`MixKVQ`) | `zhang-etal-2026-mixkvq` | ACL 2026 Long `2026.acl-long.326` | **MATCH** | Точний збіг. |
| Muller et al., `arXiv:2606.03458` (`KVarN`) | `muller-etal-2026-kvarn` | `arXiv:2606.03458` | **MATCH** | Точний збіг. |
| Song & Yoo, `arXiv:2610.19605` (`PN-Mix`) | `song-yoo-2026-pnmix` | `arXiv:2610.19605` | **MATCH** | Точний збіг. |
| Cheong, Son, Yoo, `arXiv:2610.03027` (`TaSQ`) | `cheong-etal-2026-tasq` | `arXiv:2610.03027` | **MATCH** | Точний збіг. |
| Zhang, `arXiv:2611.30027` | `zhang-2026-hopper4bit` | `arXiv:2611.30027` | **MATCH** | Точний збіг. |
| Haltiuk & Smywiński-Pohl, `2025.unlp-1.14` (`Kobza`) | `haltiuk-smywinski-pohl-2025-kobza` | UNLP 2025 `2025.unlp-1.14` | **MATCH** | Точний збіг. |
| Paniv et al., `2026.unlp-1.14` | `paniv-etal-2026-ukrainian` | UNLP 2026 `2026.unlp-1.14` | **MATCH** | У Anthology `.bib` відсутнє поле `doi` (є `url`), збережено точний Anthology-запис. |
| Alexandrov et al., `arXiv:2412.10893` (`BgGPT 1.0`) | `alexandrov-etal-2024-bggpt` | `arXiv:2412.10893` | **MATCH** | Точний збіг. |
| Alexandrov et al., `2024.findings-emnlp.1000` | `alexandrov-etal-2024-mitigating` | EMNLP Findings 2024 `2024.findings-emnlp.1000` | **MATCH** | Точний збіг. |
| MamayLM HF Blog (`2025-04-23`) | `alexandrov-etal-2025-mamaylm` | `https://huggingface.co/blog/INSAIT-Institute/mamaylm` | **MATCH** | Перевірено авторів (`Alexandrov, Yukhymenko, Vechev`) і дату (`2025-04-23`) із JSON-LD сторінки блогу. |
| Gemma-2 (база для MamayLM/BgGPT) | `gemma-team-2024-gemma2` | `arXiv:2408.00118` | **ADDED** | Додано базовий техзвіт `Gemma 2` для пар із фіксованим токенізатором (`H5`). |

*(Примітка: згадані у `related_work.md` моделі `Gemma 4` та `Qwen 3.5` є обʼєктами експериментів усередині Soualhi `arXiv:2608.09941`, а не окремими цитуваннями; `Llama-3.1`/`Llama-3.3` аналогічно всередині Chimoto/Borgersen.)*

---

## 3. Практичні дії при перенесенні тексту з `draft_v1.md` у LaTeX

1. **Зняти мітку `[check]` біля `QuaRot` (`draft_v1.md` L52):** `ashkboos-etal-2024-quarot` підтверджено напряму — QuaRot квантує KV-кеш до 4 бітів із використанням ортогональної/Адамарової ротації.
2. **Апгрейд препринтів на рецензовані конференції:** 8 робіт із `draft_v1.md`/`related_work.md` отримали офіційні proceedings у 2024–2026 рр. і вже оновлені в `references.bib` (`Marchisio` → EMNLP Findings 2024, `Arnett` → SIGUL 2024, `Pitfalls` → ACL 2026, `Spectra` → ICLR 2025, `bitnet.cpp` → ACL 2025, `Borgersen` → Springer AI 2025, `KVTuner` → ICML 2025, `TurboQuant` → ICLR 2026, `AQUA-KV` → ICML 2025, `OneRuler` & `SmolLM2` → COLM 2025).
3. **Заблоковані OpenReview-записи (`57mHZnnuEe`, `bTpo0VxebI`):** якщо автори відкриють PDF в авторизованому браузері та захочуть процитувати `Equal Tokens, Unequal Losses` у фінальному рукописі, додати `@misc{...}` з точним списком авторів (або `Anonymous`, якщо ARR лишається подвійно сліпим) і датою/URL у `references.bib` **лише після прямого читання першоджерела** — інакше ризик автоматичного відхилення через політику перевірки бібліографії EACL 2027.
4. **Замінити нерозмічені згадки** (`FLORES-200`, `NTREX-128`, `EuroLLM-1.7B`, `Qwen2.5`, `SmolLM2`, `TWN`, `WikiText-2`, `C4`, `LongBench`) на `\citep{...}` у `paper/latex/main.tex`.
