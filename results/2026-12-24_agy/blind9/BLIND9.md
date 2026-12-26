# Сліпе коло 9 — `main_8.tex` після D-A12, D-A13, D-A14, D-A16, D-A19, D-A20 (2026-12-26)

## Протокол і входи
- **Заморожено до рецензій:** `origin/agent2/2026-12-24-agy` @ `ba6da119` ([`PROTOCOL.md`](PROTOCOL.md), [`prompt.txt`](prompt.txt), [`inputs/main_8.tex`](inputs/main_8.tex)).
- **Джерело:** `origin/claude/2026-12-22-paper` @ `ce49c2472ccdc17548e1736830db6615fdea6174` (`paper/latex/main_8.tex`, `317` рядків, SHA-256 `df85c0245034ba66afa871b7dcfaa2f7804806d88f4e5a3430097040ee8e5941`).
- **Додані вердикти відносно кіл 6–8:** `D-A12` (Llama-2-7B), `D-A13` (Occiglot), `D-A14` (BgGPT-7B), `D-A15` (`Q4_K_M` на 3 парах), `D-A16` (контрольоване навчання `Llama-3.2-1B`), `D-A18` (9B pretrained base), `D-A19` (дві інші ротації кешу), `D-A20` (PLLuM/Krikri на `Llama-3.1-8B`), `D-A9` (6 додаткових родин у `Q4_K_M`).
- **Рецензенти (8 незалежних ізольованих сеансів, дві родини моделей):**
  - `g1`–`g4` (Gemini, `Model="pro"`): [`g1.md`](g1.md), [`g2.md`](g2.md), [`g3.md`](g3.md), [`g4.md`](g4.md) (`9fb77f3f`).
  - `d1`–`d4` (DeepSeek, через `ds` @ `21e6d032`): `results/2026-12-25_ds/blind9/{d1,d2,d3,d4}.md` (`SUMMARY.md`).
- Усі оцінки й тексти Phase A зафіксовані **до** веб-пошуку Phase B і збережені дослівно. Це модельні рецензії на план (`main_8.tex`), без прози, згенерованих таблиць і фігур.

## Оцінки кола 9 (шкала 1–5, крок 0.5)

| Рецензент | Модель | S | E | Overall | Рішення | Впевн. | Найсильніший пункт | (9) Єдиний дефект для reject |
|---|---|---:|---:|---:|---|---:|---|---|
| `g1` | Gemini | 2.5 | 3.5 | 3.0 | **borderline** | 4 | sibling-design + контрольований запуск 1B з одним рецептом | відсутня будь-яка downstream-задача чи engine/bf16 перевірка кешу при 4-біт NLL placebo > ефект (4/6) і `nikolic-etal-2026-displacement` |
| `g2` | Gemini | 2.5 | 3.0 | 2.5 | **borderline** | 4 | sibling-pair ідентифікація + контрольований 1B + проспективні правила | лише KL у «мертвій зоні»: 0 задач на «братах», NLL 0.002–0.007 (placebo > ефект у 4/6), немає реального кешу й пояснення `bf16` |
| `g3` | Gemini | 2.5 | 3.0 | 2.5 | **borderline** | 4 | чесний самоаудит і перевірка конфаундерів (placebo, Occiglot, ротації, 1B, NBSP) | немає доказу поза малим симульованим KL/зсувом впевненості (`bf16` різниться, 0 задач на «братах», NLL 4/6 програє placebo, чутливість не порахована на вагах/1B/Llama-2/3.1) |
| `g4` | Gemini | 2.5 | 3.0 | 2.5 | **borderline** | 4 | sibling-design + «хто платить» (загальне погіршення, що щадить навчену мову) + 1B | неперевірений симулятор кешу (post-RoPE Hadamard, 5 б/число, `bf16` розбіжність) + нуль практичного доказу на «братах» |
| `d1` | DeepSeek | 3.5 | 3.0 | 3.0 | **borderline** | 4 | sibling/placebo design | центральний результат лише в симуляторі без downstream-задачі; 4-біт NLL placebo > ефект у 4/6 клітинок |
| `d2` | DeepSeek | 3.5 | 3.0 | 3.0 | **borderline** | 4 | matched sibling design (середнє двох навчених мов) | відсутній результат кешу в реальному форматі (реальні ваги — лише 3 пари без бази) |
| `d3` | DeepSeek | 3.0 | 3.5 | 3.0 | **borderline** | 4 | sibling-pair + скасування EN + placebo + проспективні правила | відсутній другий credible controlled test (лише 1B Llama-3.2-1B, 2 сіди; Qwen3-1.7B не міряно) |
| `d4` | DeepSeek | 3.0 | 3.0 | 3.0 | **borderline** | 4 | дисципліна звітності (правила до даних, placebo, явні «не встановлено») | відсутній потужний доказ практичного наслідку KL при 4 бітах (задача неінформативна, NLL placebo > ефект) |

**Підсумок кола 9:** **8/8 `borderline`** (0 `accept`, 0 `reject`).
- Gemini (`g1`–`g4`): середні **S `2.50` / E `3.125` / Overall `2.625`** (`2.5–3.0`).
- DeepSeek (`d1`–`d4`): середні **S `3.25` / E `3.125` / Overall `3.00`** (усі 4 — `3.0`).
- Разом (`n = 8`): середні **S `2.875` / E `3.125` / Overall `2.81`**.

## Зіставлення з колами 6–8

| Коло | Модель | Вхід | Рішення (довгий / `main_8.tex`) | S | E | Overall |
|---|---|---|---|---:|---:|---:|
| Коло 6 (`REVIEWS.md`) | Claude (4) | `long.md` (до D-A12..20) | 4/4 `accept` | — | — | `3.5` |
| Коло 7 (`BLIND7.md`) | Gemini (4) | `long.md` (до D-A12..20) | 4/4 `borderline` | `2.5–3.0` | `3.0–3.5` | `2.5–3.0` |
| Коло 8 (`BLIND8.md`) | DeepSeek (4) | `long.md` (до D-A12..20) | 3/4 `borderline`, 1/4 `accept (weak)` | `2.5–3.0` | `3.5–4.0` | `3.0–3.5` |
| Коло 8 (`r5`, `BLIND8.md`) | DeepSeek (1) | `main_8.tex @ 9f2349fa` | 1/1 `borderline` | `2.5` | `3.0` | `2.5` |
| **Коло 9 (це коло)** | **Gemini (4)** | **`main_8.tex @ ce49c247`** | **4/4 `borderline`** | **`2.5` (сер. `2.50`)** | **`3.0–3.5` (`3.125`)** | **`2.5–3.0` (`2.625`)** |
| **Коло 9 (це коло)** | **DeepSeek (4)** | **`main_8.tex @ ce49c247`** | **4/4 `borderline`** | **`3.0–3.5` (`3.25`)** | **`3.0–3.5` (`3.125`)** | **`3.0` (`3.00`)** |

**Динаміка:** на прямому порівнянні `main_8.tex` (DeepSeek `r5` → `d1`–`d4`) **Soundness зріс з `2.5` до `3.25` (`+0.75`), Overall — з `2.5` до `3.0` (`+0.5`)** і зникли поодинокі `reject`/`accept` розкиди. Gemini лишився на `borderline` (`2.5–3.0`), бо попри закриття старих закидів про рецепт і кількість родин, усі 8 рецензентів уперлися в одну стелю — **немає задачі на «братах» та реального формату кешу**.

## Закиди кіл 6–8: що закрито, а що лишилось

### Закрито (або суттєво послаблено)
- **Немає контрольованої адаптації з однаковим рецептом (головне `(9)` кіл 6–8):** частково закрито через `D-A16` (`Llama-3.2-1B`, 100M токенів, 2 сіди; власна частка `0.47` кеш / `0.69` ваги). *Хвіст:* `d3` лишив це як `(9)` через лише 1 базу й 2 сіди (`Qwen3-1.7B` не завершено).
- **Лише дві родини / залежність від одного виробника (`Gemma` + `Bielik/LeoLM`):** закрито по числу пар/родин (`D-A12` Llama-2-7B чесно як `undetermined`, `D-A13` Occiglot, `D-A14` BgGPT-7B, `D-A20` PLLuM/Krikri на `Llama-3.1-8B` — 5 пар, 4 бази, 3 родини).
- **Залежність симулятора кешу від однієї матриці обертання:** закрито для 9B і 7B через `D-A19` (дві інші випадкові ротації, повтор на обох корпусах; лишились 4B і Llama-2-7B).
- **Лише симулятор ваг, немає реального формату рушія:** закрито на 3 із 5 пар через `D-A15` (`Q4_K_M`, хоча без базових моделей і на іншому формульному визначенні бітів).
- **Лише IT-база на 9B (`D-A18`) та подвійне округлення / прогалини цитат кола 7 (`Nikolić 2026`, `Zheng 2024`, `Liu & Niehues 2025`):** внесено й закрито.

### Лишились відкритими (спільні причини `borderline`)
1. **Немає жодної downstream-задачі на «братах» + слабкий 4-бітний NLL** (`placebo > ефект` у 4/6 клітинок, `0.002–0.007` натів/токен, єдина задача `number search` недопотужнена, `nikolic-etal-2026-displacement` каже про «тиху зону» KL) — **головне `(9)` для 6 із 8 рецензентів** (`g1, g2, g3, g4, d1, d4`).
2. **Кеш лише в симуляторі + нез'ясована розбіжність `bf16`** (рядок 276 каже, що `bf16` дає інший KL; основний `dtype` не вказано; немає `llama.cpp` `q4_0`/`q8_0` KV-кешу чи `KIVI`) — `g1`–`g4`, `d1`, `d2`.
3. **Поправка на чутливість виходу (`1 − ∑p²`) зрізає 24–40% ефекту, але не порахована** для `Llama-2-7B`, `Llama-3.1-8B`, ваг, `Q4_K_M`, `Llama-3.2-1B` (де NLL BG впав у 2.5–3× сильніше за UK) і залишку `+0.17` у розділі 5 — `g1`–`g4`.
4. **Неповні/неоднорідні клітинки:** немає ваг/`Q4_K_M` для `Llama-3.1-8B`, немає `Q4_K_M` для `Llama-2-7B` і баз, немає другої бази `Qwen3-1.7B` у `D-A16` (`d3`), не пояснено `Qwen3-1.7B r = −0.11` / `Qwen3-8B` / `Gemma-3-27B`.
5. **Перевантаженість 8 сторінок і структура:** оцінка `5410` слів застаріла після правок 25–26.12 (без ~350–375 слів підписів), секція 6 виглядає слабким третім міні-дослідженням, секція 7 дублює `Limitations`, 0 винесених рівнянь, не вказано довжину вікна й `bootstrap` B.

### Нові конкретні суперечності й баги в `main_8.tex @ ce49c247` (обов'язково виправити перед прозою)
1. **Пряма суперечність — `Llama-3.1-8B`/`PLLuM` на WMT24++ (`g2, g3, g4`):** рядки 131–132 пишуть, що всі 3 моделі виміряні на WMT24++ (`0.53`, `PLLuM 0.90, Krikri 0.85`), а рядок 189 досі каже `Llama-3.1-8B and its Polish adaptation PLLuM were not run there`. (Плюс арифметика 11→8 пар у рядку 189.)
2. **«same tokenizer» суперечить `Krikri`/`BgGPT-7B` (`g1, g2, g3, g4, d1, d4`):** рядки 42/95 обіцяють однаковий токенізатор, а рядки 130–131 визнають розширення словника (`Krikri` раховано *per token*, хоча «four of five» поєднує його з *same-text*).
3. **«always» в анотації про «who pays» (`g1, g2, g3, g4, d2`):** рядок 49 суперечить рядку 182 (4B IT: усі мови впали), відсутності `Llama-3.1-8B` у розд. 4.5 та рядку 156 (`1B weights`: власне падіння `0.69`).
4. **Плутанина `Q4_K_M` і формул бітів (`g1`–`g4`, `d2`):** рядок 44 поруч ставить `½ log₂` (`0.17/0.41/0.85`) і curve-crossing (`0.25–1.01`/`0.21–0.84`), фраза `"the cache stays simulated"` читається двозначно; рядок 230 згадує 8-бітні активації, рядок 111/253 — «weights only»; `4.8–5.1` (Tab. 1) vs `4.8–5.3` (Tab. 2); рядок 235 досі каже `"only place with a real format"`.
5. **Незакритий `Qwen3-8B` і 19 vs 25 моделей (`g1`–`g4`, `d2`):** рядок 195 лишає пул 19 моделей «очікує оновлення після 26.12».
6. **Зміни знаків і дрібні дефекти:** flips `+`/`−` у рядках 141/176/178/182/189; «card» = model card і GPU; `"over 21 random seeds"` (рядок 126) слід назвати bootstrap RNG seeds; `only in MamayLM` (рядок 178) потребує `"on both corpora"`; `Qra-1B` (рядок 192) без числа; відсутні `\cite` для `Krikri` й `FineWeb-2`; `\input{pending}`, `\ownertodo`, коментар `% Не можна` (рядок 7).

## Пропущені роботи (Phase B — звірено з `references.bib` і `main_8.tex` @ `ce49c247`)

Усього 24 унікальні перевірені URL від 8 рецензентів: **6 уже є в `references.bib`, але НЕ цитуються в `main_8.tex`**, і **18 відсутні й у `references.bib`, і в `main_8.tex`**.

### Є в `references.bib`, але НЕ цитуються в `main_8.tex` (6)
| Робота | Ключ у `references.bib` / URL | Хто назвав |
|---|---|---|
| Ashkboos et al. (2024, NeurIPS) — *QuaRot* | `ashkboos-etal-2024-quarot`, https://arxiv.org/abs/2404.00456 | `g1, g2, g3, g4` |
| Liu et al. (2024, ICML) — *KIVI* | `liu-etal-2024-kivi`, https://arxiv.org/abs/2402.02750 | `g1, g4, d3` |
| Hooper et al. (2024, NeurIPS) — *KVQuant* | `hooper-etal-2024-kvquant`, https://arxiv.org/abs/2401.18079 | `g3, g4, d3` |
| Soualhi (2026) — *The Multilingual Quantization Tax* | `soualhi-2026-quanttax`, https://arxiv.org/abs/2608.09941 | `g2, g3, d1, d3, d4` (**5/8**) |
| von Rad et al. (2026) — *UniComp* | `von-rad-etal-2026-unicomp`, https://arxiv.org/abs/2602.09130 | `d1` |
| Alexandrov et al. (2024) — *Mitigating Catastrophic Forgetting... via Model Merging* | `alexandrov-etal-2024-mitigating`, https://arxiv.org/abs/2407.08699 | `d2, d4` |

### Дійсно відсутні у `references.bib` і `main_8.tex` (18)
| Робота | Рік / місце / URL | Хто назвав | Чому релевантна |
|---|---|---|---|
| **Ahuja, Blevins — *Specializing Without Forgetting*** | 2026, https://arxiv.org/abs/2606.00284 | `g3, g4, d1, d3, d4` (**5/8**) | Аналізує забування при CPT саме на `gemma-3-4b` (база двох пар «братів»). |
| Shao et al. — *FlagRot* | 2026, https://arxiv.org/abs/2611.03992 | `g2` | Показує, що сліпе обертання Hadamard на чанках 32 створює нові піки в плоских чанках. |
| Ayadi et al. — *Reliability Scaling Laws for Quantized LLMs* | 2026, TMLR, https://arxiv.org/abs/2607.10855 | `g2` | Простежує KL, калібрування й невизначеність на 2/3/4/8 бітах (пік на 4 бітах). |
| Al Hakim et al. — *Preserving Fairness and Safety in Quantized LLMs...* | 2026, Findings ACL (`993`), https://aclanthology.org/2026.findings-acl.993/ | `g1` | Нерівномірна поведінкова деградація INT4 на кількох мовах включно з турецькою. |
| Graham, Haddow, Koehn — *Statistical Power and Translationese...* | 2020, EMNLP (`6`), https://aclanthology.org/2020.emnlp-main.6/ | `g1` | Потужність тестів і translationese в паралельних оцінюваннях. |
| Abbes et al. — *Revisiting Replay and Gradient Alignment for CPT* | 2025, CoLLAs, https://arxiv.org/abs/2508.01908 | `g1` | Replay і вирівнювання градієнтів при багатомовному CPT на Llama. |
| Kanjirangat et al. — *Tokenization and Representation Biases...* | 2025, EMNLP (`1224`), https://aclanthology.org/2025.emnlp-main.1224/ | `g2` | Розрізняє Tokenization Parity та Information Parity на близьких різновидах мов. |
| Kunz — *Dialects of Translationese Shape LM Learning* | 2026, Findings EMNLP (`2272`), https://aclanthology.org/2026.findings-emnlp.2272/ | `g3` | Діалекти translationese й напрямок перекладу (прямо до розд. 5). |
| Li, Ji, Luo, Tiedemann — *Rethinking Multilingual CPT: Data Mixing...* | 2025, COLM, https://arxiv.org/abs/2504.04152 | `g4` | 36 конфігурацій міксування даних при CPT і негативна інтерференція між мовами. |
| Lee et al. — *Equity with Efficiency* | 2026, https://arxiv.org/abs/2606.15044 | `d1` | Порівняння паритетних токенізаторів на 1.5B моделях із тими самими даними. |
| Su, Cheng — *PatTransBench* | 2026, https://arxiv.org/abs/2610.16538 | `d1` | Залежні від напрямку ефекти 4-бітного квантування, замасковані середніми. |
| Schmidt et al. — *Tokenization Is More Than Compression* | 2024, EMNLP, https://arxiv.org/abs/2402.18376 | `d2` | Менше токенів не означає автоматично кращу якість — застереження для розд. 5. |
| Tejaswi et al. — *Exploring Design Choices for Language-Specific LLMs* | 2024, Findings EMNLP, https://arxiv.org/abs/2406.14670 | `d2` | Вплив вибору рецепта (база, vocab extension, CPT, init) при мовній адаптації. |
| Elhady et al. — *Emergent Abilities... under CPT for Language Adaptation* | 2025, ACL, https://arxiv.org/abs/2506.00288 | `d2` | Роль англійського replay при CPT для збереження можливостей навіть за сталої перплексії. |
| Glocker et al. — *Outgrowing the Curse of Multilinguality* | 2026, Findings AACL, https://arxiv.org/abs/2512.10772 | `d2` | Стратегії масштабування мовної адаптації й забування англійської. |
| Owodunni, Kumar — *Continually Adding New Languages...* | 2025, https://arxiv.org/abs/2509.11414 | `d3` | Катастрофічне забування при CPT і layer-selective LoRA/freezing. |
| Dobrovolskyi — *Beyond Two Bytes per Letter* | 2026, https://arxiv.org/abs/2608.21384 | `d4` | 68–121% токенізаційний оверхед для української й кирилиці. |
| Lukauskas — *Lost in Compression* | 2026, https://arxiv.org/abs/2608.26175 | `d4` | Аудит компресії промптів на 10 мовах із контролем токенізаторів. |
