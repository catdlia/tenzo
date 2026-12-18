# Звіт: швидкість KV-типів llama.cpp на `rpi4` + аналіз новизни та вимоги SlavicNLP 2027

- **Гілка:** `agent2/2026-12-19-pi-llamacpp` (від `agent2/2026-12-17-rpi4@70895b5`)
- **Дата старту:** `2026-12-18` (сесія `18→19.12`)
- **Живлення ноута:** `AC=1`, батарея `100%`

---

## 1. Стан блоків A0–A2

| Блок | Опис | Статус | Ключовий результат / артефакти | Коміт |
|---|---|---|---|---|
| **A0** | Перевірка і синхронізація `B2_q8_v2` | **DONE** | Уже зібрано, перевірено (`sha256sum` 7/7 файлів збігається з `rpi4`), проаналізовано та інтегровано в `70895b5` (`STATUS=done 2026-12-18T12:31:02+02:00`); [b2_q8_summary.md](../2026-12-17_rpi4/B2_q8_v2/b2_q8_summary.md), [RPI4_REPORT.md](../2026-12-17_rpi4/RPI4_REPORT.md) | `70895b5` (базовий) |
| **A1** | Швидкість і памʼять KV-типів `llama.cpp` на `rpi4` (`Qwen2.5-1.5B-Instruct Q8_0`) | **RUNNING (`rpi4` setsid, 3/28 items)** | `d0_rep1..3` пройдені (`3/3 valid` attempt 1, `temp <= 62.8C`, `2147.50 MHz`, `throttled=0x0`, `swap Δ=0`); зараз рахується `d4096_rep1_f16_f16` (`25` пунктів + RSS-прохід лишилось, ETA ~`6.5 год`); [PLAN.md](PLAN.md), [fa0_probe.txt](fa0_probe.txt), [meta.json](meta.json) | `ded2f1e` |
| **A2** | Пошук новизни, `related_work.md`, `SUBMISSION_REQUIREMENTS.md` | **DONE** | Охоплено arXiv, ACL Anthology, OpenReview, GitHub `llama.cpp`, OpenAlex і HF; вердикт новизни **`частково`** (`ні` щодо прямої роботи з KV-квантизації на паралельних текстах; знайдено `KV-CoRE` `2602.05929` та ARR Oct 2026 `Equal Tokens, Unequal Losses` з eviction); оновлено [related_work.md](../../paper/related_work.md), створено [NOVELTY_CHECK.md](NOVELTY_CHECK.md) та [SUBMISSION_REQUIREMENTS.md](../../paper/SUBMISSION_REQUIREMENTS.md) | `3c09f4d` |
| **B1** | Браузерна перевірка *Equal Tokens, Unequal Losses* (`openreview:57mHZnnuEe`) | **DONE (OpenReview gated)** | OpenReview редіректить на `/challenge` (*«Verifying your browser»*); браузер зупинено без обходу, PDF не відкрився (`[не перевірено напряму з PDF]`); додано докладний абзац *«Чим ми відрізняємось»* у [NOVELTY_CHECK.md](NOVELTY_CHECK.md) | `ea26640` |
| **B2** | Першоджерельний `paper/references.bib` + аудит цитувань `draft_v1.md` | **DONE** | Зібрано `57` першоджерельних записів BibTeX (`0` не-ASCII, збалансовані дужки) у [references.bib](../../paper/references.bib) (ACL Anthology, arXiv, NeurIPS, ICML/PMLR, ICLR, JMLR, COLM, DOI, GitHub, HF); виконано повний аудит `draft_v1.md` і `related_work.md` у [CITATION_AUDIT.md](CITATION_AUDIT.md) (апгрейд 8+ препринтів на конференції, знято `[check]` біля QuaRot, 2 заблоковані OpenReview-записи виключено з `.bib` до ручної перевірки; `paper/*.md` не змінено) | `7b88071` |
| **B3** | Офіційний LaTeX-каркас ACL (`paper/latex/`) | **DONE (static check; TeX not installed)** | Завантажено офіційний ACL шаблон `acl-org/acl-style-files@d5adc823` (`acl.sty`, `acl_natbib.bst` зі збереженим LPPL-заголовком, `UPSTREAM_ACL_README.md`), симлінк `references.bib -> ../references.bib`, каркас [main.tex](../../paper/latex/main.tex) (`[review]`, заголовки з `draft_v1.md` + TODO без перенесення тексту, обовʼязковий `\section*{Limitations}`, `\input{../../results/paper/tables.tex}`); `latexmk`/`pdflatex`/`bibtex` на ноуті відсутні (не встановлювались); статична перевірка пройдена (`57/57` ключів у `.bib`, `0` PDF) | (поточний коміт B3) |

---

## 2. Початковий стан стенда `rpi4` і підготовка A1

- **Диск (`/`):** `4201 MiB` вільно після клону `llama.cpp` (`254 MiB`), GGUF (`1.89 GB`) і збірки `llama-bench` (`45 MiB`) — безпечно вище порога `3072 MiB`.
- **Памʼять:** `7818 MiB` RAM, `2047 MiB` zram swap (`0 MiB` зайнято навіть під час `d=16384`).
- **Терміка й частота на пілоті `f16/f16`:** `throttled=0x0` на всіх глибинах, частота `2147.50–2147.55 MHz`, пікова зафіксована температура на `d=16384` `68.6 °C < 80.0 °C`.
- **Перевірка `-fa 0` (`fa0_probe.txt`):** `f16/f16` і `q4_0/f16` працюють (`exit_code=0`), тоді як будь-яка конфігурація з квантованим `V` (`f16/q4_0`, `q8_0/q8_0`, `q4_0/q4_0`) падає з `exit_code=1` (`llama_init_from_model: quantized V cache requires flash_attn to be enabled`).

---

## 3. Короткий підсумок A2 (новизна та CFP SlavicNLP 2027)

- **Новизна (`NOVELTY_CHECK.md`):**
  - Прямої публікації з втрат **квантизації KV-кешу** (`f16`/`q8_0`/`q4_0` або тернарної) на **паралельних текстах** між мовами або систематичного профілю `-ctk/-ctv` `llama.cpp` на edge-CPU та неанглійських текстах **не знайдено**.
  - Найближчі суміжні роботи на боці KV-кешу: **`KV-CoRE` (`arXiv:2602.05929v2`)** (SVD low-rank стиснення, без квантизації та без паралельних корпусів) та анонімна подача **ACL ARR Oct 2026 *Equal Tokens, Unequal Losses* (`openreview.net/forum?id=57mHZnnuEe`, `[не перевірено напряму з PDF]`)** (фіксовані токенні бюджети **eviction** vs фертильність; браузерна перевірка B1 `2026-12-18` наштовхнулася на сторінку антибот-перевірки OpenReview `/challenge` *«Verifying your browser»* й була зупинена без обходу). У [NOVELTY_CHECK.md](NOVELTY_CHECK.md) додано розмежування: ми досліджуємо квантизацію (а не eviction), а декомпозиція `H2` (`ratio_lt4` across 11 langs) + дизайн пар з незмінним токенізатором (`MamayLM`/`BgGPT` vs `Gemma-2-9B`, `H5`) показують вирішальну роль **компетентності моделі**, а не лише токенної фертильності.
  - **MamayLM і BgGPT (Gemma-2-9B):** перевірено за першоджерелами (`arXiv:2412.10893`, `2024.findings-emnlp.1000`, блог MamayLM, конфіги HF) — обидва застосовують CPT + model merging і **зберігають токенізатор Gemma-2 без розширення словника** (`vocab_size=256000`).
- **Вимоги SlavicNLP 2027 @ EACL 2027 (`paper/SUBMISSION_REQUIREMENTS.md`):**
  - **Дедлайни:** Direct submission **9 січня 2027** на сайті CFP (увага: OpenReview API `SlavicNLP/-/Submission` показує `2027-01-13 23:59 AoE` — орієнтуватися на **9 січня 2027 AoE**!); Shared task **13 січня**; ARR commitment **16 січня (`11:59 AoE`)**; notification **23 січня**; camera-ready **30 січня**; воркшоп **9–14 березня 2027** (на сайті EACL — неділя 14 березня, гібридний формат).
  - **Ліміти й формат:** ACL Proceedings two-column A4 (`[review]`), **Long 8 стор.** (`+1` camera-ready, **double-blind**), **Short 4 стор.** (`+1` camera-ready, анонімність опційна), **References до 2 стор.**, **Limitations обовʼязковий** + Ethics опційний (обидва без ліміту, але розбіжність у розміщенні: CFP каже *після References*, ACLPUB — *перед References*), Appendices без ліміту; OpenReview-профілі обовʼязкові для всіх авторів.
  - **Політика препринтів і перевірок:** періоду анонімності немає (arXiv дозволено), але EACL 2027 перевіряє бібліографію через **GPTZero** (вигадані/неперевірені посилання → desk rejection + 2-річний бан) і ліміт `<= 10%` текстового перекриття.

---

## 4. Що не можна заявляти

- Із блоку **A1** не можна робити жодних висновків про **якість** (perplexity / задачі) моделей чи KV-типів — тут вимірюються лише швидкість (`pp`, `tg`) і памʼять (піковий `RSS` та розрахункові байти KV/токен).
- Числа з інвалідованих гейтами спроб заборонено включати в підсумкові медіани.
- Не можна заявляти «попередньої роботи на боці KV-кешу взагалі немає» без урахування `KV-CoRE` (`2602.05929`) та ARR Oct 2026 *Equal Tokens, Unequal Losses* (`57mHZnnuEe`, `[не перевірено напряму з PDF]`), які мають бути явно розмежовані в `related_work.md`.
- Не можна вигадувати або приписувати деталі/числа з PDF *Equal Tokens, Unequal Losses*, доки автори не відкриють його вручну через залогінений браузер OpenReview.

---

## 5. Питання власнику

1. Для фінальної верифікації перед цитуванням у камерній або сабмішен-версії: чи відкриєте вручну `https://openreview.net/forum?id=57mHZnnuEe` під авторизованим OpenReview-акаунтом, щоб зчитати точні методи eviction / моделі / мови з PDF?
