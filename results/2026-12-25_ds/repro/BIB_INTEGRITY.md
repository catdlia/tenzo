# Цілісність бібліографії `main_8.tex` (read-only аудит)

Дата: 2026-12-26. Гілка: `agent2/2026-12-25-ds`. Скрипт: `results/2026-12-25_ds/repro/audit_bib_integrity.py`.

Джерело (лише `git show`, read-only): `origin/claude/2026-12-22-paper` @ `0d9f2d232ad8748806fda17e60b8f1dd7b39ccf8`.

- `paper/latex/main_8.tex`;
- `paper/latex/references.bib` — символічне посилання; реальний файл `paper/references.bib`.

Команда: `python3 results/2026-12-25_ds/repro/audit_bib_integrity.py`.

## Підсумок

- **Критичних розбіжностей: 0**.
- **Попереджень: 2**: відносні внутрішні шляхи в коментарях: 13 згадок у 9 рядках; рік у суфіксі ключа != year: 1.
- Записів `.bib`: **106** (унікальних 106, дублікатів 0).
- Ключів цитування: **44** унікальних, **48** входжень (`\citealp` 2, `\citep` 34, `\citet` 1).
- Відсутніх у `.bib` ключів: **0**; невикористаних записів: **62**.
- Роки: 2016–2026, невалідних 0.
- URL: 105 (невалідних 0); DOI: 62 (невалідних 0).
- Анонімність: email-рядків 0, абсолютних шляхів 0, \author не-анонімних 0, ідентифікуючих команд 0.

## 1. Цитування ↔ `.bib`

Відсутні ключі: **немає**.
Порожні/неналежні команди цитування: **немає**.

## 2. Дублікати ключів

**Немає**.

## 3. Невикористані записи `.bib`

Усього **62** записів не цитуються в `main_8.tex` (це нормально для спільної бібліотеки; список для рішення збирача/автора):

- `abdin-etal-2024-phi4`
- `alexandrov-etal-2024-mitigating`
- `andreiace-2026-llamacpp21297`
- `arnett-etal-2024-bit`
- `ashkboos-etal-2024-quarot`
- `bai-etal-2024-longbench`
- `bakouch-etal-2025-smollm3`
- `bandarkar-etal-2024-belebele`
- `ben-allal-etal-2025-smollm2`
- `chen-etal-2026-pitfalls`
- `cheong-etal-2026-tasq`
- `duan-etal-2026-lutkv`
- `falcon-team-2024-falcon3`
- `gokhale-etal-2026-kvpareto`
- `gonzalez-agirre-etal-2025-salamandra`
- `granite-team-2025-granite33`
- `grattafiori-etal-2024-llama3`
- `haltiuk-smywinski-pohl-2025-kobza`
- `hooper-etal-2024-kvquant`
- `kaushal-etal-2025-spectra`
- `kim-etal-2025-oneruler`
- `kim-etal-2026-gsrq`
- `kocon-etal-2025-pllum`
- `kth8-2026-llamacpp20969`
- `li-etal-2022-twn`
- `li-etal-2025-antkv`
- `li-etal-2026-kvmix`
- `liu-etal-2024-kivi`
- `ma-etal-2024-bitnet158`
- `ma-etal-2025-bitnet2b4t`
- `martins-etal-2025-eurollm`
- `martins-etal-2025-eurollm9b`
- `merity-etal-2016-wikitext`
- `microsoft-etal-2025-phi4mini`
- `mistral-2024-nemo`
- `muller-etal-2026-kvarn`
- `nedelkoski-etal-2026-e8kv`
- `nllb-team-2022-flores200`
- `olmo-team-2024-olmo2`
- `ovcharov-2026-ukrainian`
- `paniv-etal-2026-ukrainian`
- `qwen-2025-qwen25`
- `raffel-etal-2020-t5`
- `roy-etal-2026-tokenization`
- `ruf-detyniecki-2026-energy`
- `saxena-roy-2025-kvlinc`
- `shah-kukkala-2026-local`
- `shutova-etal-2025-aquakv`
- `soualhi-2026-quanttax`
- `su-etal-2025-accurate`
- `tao-etal-2025-asymkv`
- `von-rad-etal-2026-unicomp`
- `wang-etal-2024-bitneta48`
- `wang-etal-2025-bitnetcpp`
- `yang-etal-2025-qwen3`
- `zandieh-etal-2026-turboquant`
- `zhang-2026-hopper4bit`
- `zhang-etal-2024-cq`
- `zhang-etal-2024-tinyllama`
- `zhang-etal-2026-mixkvq`
- `zhou-etal-2025-dynamickv`
- `zhou-etal-2026-multialloc`

## 4. Формати років, URL, DOI

- Роки: усі 106 записів мають 4-цифровий рік у діапазоні 1900–2026; невалідних: 0.
- Попередження (не помилка): рік у суфіксі ключа не збігається з полем `year`:
  - `li-etal-2026-kvmix`: `year=2025`, суфікс ключа `2026`.
- URL: перевірено 105 за шаблоном `https?://…` без пробілів/дужок; невалідних: 0.
- DOI: перевірено 62 за шаблоном `10.xxxx/…`; невалідних: 0.
- Записи без URL або DOI: 0.

## 5. Анонімність і сирі локальні шляхи

- Email-подібні рядки в `main_8.tex` і `.bib`: **0**.
- Абсолютні домашні/локальні шляхи (`/home/…`, `/Users/…`, `C:\…`, `file://…`): **0**.
- Поле `\author` рукопису: `Anonymous ACL submission` (рядок 53, анонімно: так).
- Ідентифікуючі команди (`\email`, `\affiliation`, `\institute`, `\address`, `\orcid`, `\thanks` з непорожнім аргументом): **0**.
- Автори в записах `.bib` — це метадані цитованих робіт (не автори рукопису); їх не анонімізують.

### Попередження: відносні внутрішні шляхи в тек/коментарях

Згадок: 13 у 9 рядках джерел.

Це не абсолютні домашні шляхи й не рендериться в PDF (лише рядки коментарів `%`), але в review-версії джерела лишаються посилання на внутрішню структуру проєкту; варто прибрати перед публікацією source. Звичайні `\includegraphics{figures/...}` у тексті не входять до цього списку.

- `main_8.tex:3`: `paper/outline_8_train.md` — _% SlavicNLP 2027 @ EACL 2027, LONG paper, review version. Plan: paper/outline_8_train.md; guide for the owner: paper/WRITE_ME.md._
- `main_8.tex:3`: `paper/WRITE_ME.md.` — _% SlavicNLP 2027 @ EACL 2027, LONG paper, review version. Plan: paper/outline_8_train.md; guide for the owner: paper/WRITE_ME.md._
- `main_8.tex:5`: `paper/SUBMISSION_REQUIREMENTS.md` — _% Limits (paper/SUBMISSION_REQUIREMENTS.md): 8 pages of content; Limitations, Ethics, references and appendix do not count._
- `main_8.tex:7`: `paper/numbers_short.md` — _% "% Ge1" after a bullet = row of paper/numbers_short.md; its column "Не можна" lists what must not be claimed._
- `main_8.tex:8`: `scripts/sibling_table.py` — _% Table 1: scripts/sibling_table.py, then paper/scripts/build_table_siblings.py. Table 2: paper/scripts/build_table_text_cost.py._
- `main_8.tex:8`: `paper/scripts/build_table_siblings.py.` — _% Table 1: scripts/sibling_table.py, then paper/scripts/build_table_siblings.py. Table 2: paper/scripts/build_table_text_cost.py._
- `main_8.tex:8`: `paper/scripts/build_table_text_cost.py.` — _% Table 1: scripts/sibling_table.py, then paper/scripts/build_table_siblings.py. Table 2: paper/scripts/build_table_text_cost.py._
- `main_8.tex:9`: `figures/fig_who_pays_*.pdf` — _% Figure 1: figures/fig_who_pays_*.pdf, drawn from the same window sums. Figure 2: paper/scripts/plot_paper_figures.py._
- `main_8.tex:9`: `paper/scripts/plot_paper_figures.py.` — _% Figure 1: figures/fig_who_pays_*.pdf, drawn from the same window sums. Figure 2: paper/scripts/plot_paper_figures.py._
- `main_8.tex:59`: `paper/novelty.md` — _\item what we did not find in the literature: models adapted from one base to different languages, compared under compression; wording ``we did not find'', never ``first'' % paper/_
- `main_8.tex:265`: `paper/AI_DISCLOSURE_TODO.md` — _% The authors write this themselves: paper/AI_DISCLOSURE_TODO.md (also on its place in a review version)_
- `paper/references.bib:2`: `paper/CITATION_CHECK.md` — _% Second check of every entry cited in main.tex: 2026-12-21, see paper/CITATION_CHECK.md_
- `paper/references.bib:7`: `results/2026-12-19_pi_llamacpp/CITATION_AUDIT.md` — _% See results/2026-12-19_pi_llamacpp/CITATION_AUDIT.md for full mapping and audit notes._

## Висновок

Критичних проблем немає: усі ключі цитування є в `.bib`, дублікатів немає, роки/URL/DOI валідні, email/абсолютних шляхів/незведених імен авторів рукопису немає. Попередження (відносні внутрішні шляхи та рік у суфіксі одного ключа) не впливають на рендер PDF, але їх варто врахувати перед публікацією джерел.
