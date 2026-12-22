# E13 — стан сесії, зроблене й що чекає даних

Гілка: `claude/2026-12-20-e13` (сесія 19.12.2026, продовжена 21.12.2026). План:
`results/2026-12-20_e13/PLAN.md` (початковий коміт `142bf18`). **Реальні E13 rel-рядки є у вхідних гілках**
(`claude/2026-12-19-ggmlbridge`: `e13_rows_qwen2.5-3b.csv` коміт `46bcd17`, `e13_rows_qwen2.5-0.5b.csv` +
`e13_rows.csv` коміт `1eae5f0`; `agent2/2026-12-20-e13`: `table_e13_survey.csv` коміти `0854ac3` (m1) +
`d58d60e` (m2) + `d623b17` (m3) + `4e4a9f5` (m4), 1488 рядків, 6 моделей G_main). **G_main повний (6/6)**,
тому на 22.12.2026 обчислено **S1 і S2** (перші вердикти E13 на реальних даних) і зафіксовано список
конфігів S1-V; **S3/S4 не обчислено** (набір S 14/17 моделей, 6 нових лише EN+UK — неповний); **S1-V обчислено на повних NTREX 160/160 (6/6 G): «невизначено»** (4/4 FLORES-порушень відтворено, але всі в одній родині Qwen; див. §3.4b). У цій гілці E13-рядків не закомічено; усе нижче — стан інфраструктури, ids, перевірки, покриття,
S1/S2 і відкриті питання.

## Що відомо зараз (22.12.2026, 16:55 EET)

- Поправки **A2, A3, A4** дослівно дописані в `PLAN.md` окремим комітом **`8842de2`** (push до даних);
  sha256 файлу `3f8aea8b41b2939702abc57e1eb73649011730dac2e2286a39e124561ea325b4`.
- **S1-V ids за A4** готові й закомічені: **`c08bac9`** — 32 вікна NTREX-128 × 8 основних мов × 6 моделей
  набору G (40 файлів ids + `s1v/meta.json`), 0 перетину документів з H4, офіційні sha256 NTREX звірені.
- `analyze_e13.py` і `kvselect` оновлені (**`d05a710`**): `pass_inherited` = pass із позначкою в таблицях;
  правило `n_ctx` A3 (окрема `s1v/meta.json` для NTREX-рядків); вердикт S1-V за A4 (відтворено / не
  відтворено / невизначено / немає порушень); команда `--print-s1v-configs` з CSV FLORES. Тести: **43 passed**.
- Вхідні гілки: survey `agent2/2026-12-20-e13` на `960d46e` (m1 Qwen2.5-1.5B + m2 Qwen3-1.7B-Base і
  Llama-3.2-3B + m3 Gemma-3-4B-PT + m4 EuroLLM-1.7B і Llama-3.1-8B G_main; `table_e13_survey.csv` = **1620 рядків,
  12 моделей** [6 G × 248 + 6 S × 22 EN+UK], усі гейти pass; **`960d46e` (16:53): s_enuk_3b** — Gemma-3-1B-PT retry,
  +22 рядки, 0.1464 GPU-год; **S EN+UK complete 6/6**, разом 12 моделей; `ed9d2ea` підготував S1-V NTREX jobs `s1v_1..3` на наших заморожених
  `s1v/configs.json`/`s1v/meta.json` (sha256 `c696f616…`/`7ae8ba8a…`); `e20bd2f` s1v_1 (56 рядків), `94073e4` s1v_2
  (+56 → 112); **`87e78c6` (10:14) — s1v_3 COMPLETE** (eurollm-1.7b + llama-3.1-8b, +48 → 160 рядків,
  **S1-V 6/6 G, 160/160**, усі гейти pass)); T54
  `claude/2026-12-19-ggmlbridge` (на 22.12 06:40 `b7f201f`; E13 CSV без змін): `e13_rows_qwen2.5-3b.csv` (`46bcd17`),
  `e13_rows_qwen2.5-0.5b.csv` + `e13_rows.csv` (`1eae5f0`, 176 рядків). Colab `bb12343`: даних E13-L ще
  немає (лише alloc_loop); E13L-A3 у `5eea704`.
- **Покриття (без вердиктів, 22.12 06:40):** set G на основних мовах: **6 з 6** моделей (`qwen2.5-1.5b`,
  `qwen3-1.7b-base`, `llama-3.2-3b`, `gemma-3-4b-pt`, `eurollm-1.7b`, `llama-3.1-8b`), по 248/248
  (31 конфіг × 8 мов) — **G_main повний**; set S на сітці C × 8 основних: **8 з 17** моделей (усі 6 G +
  `qwen2.5-0.5b`, `qwen2.5-3b`, плюс 6 S-додаткових (`qwen3-0.6b-base`, `llama-3.2-1b`, `qwen3-4b-base`,
  `smollm2-1.7b`, `olmo-2-0425-1b`, `gemma-3-1b-pt`) лише на EN+UK по 22/88 клітинок кожна), G-моделі мають повні 248;
  набір S неповний →
  **вердиктів S3/S4/S1-V немає**; **S1 і S2 обчислено** на повному G, список конфігів S1-V
  зафіксовано в `s1v/configs.json` до запуску NTREX (див. §3.4a). **S1-V повністю:** 160/160 рядків (6/6 моделей G), усі гейти pass; вердикт A4 «невизначено» (4/4 відтворено, але одна родина Qwen; §3.4b). `kv_bytes_check.csv` —
  **609 блоків, усі match=True, 16/16 пар** (додано 100 блоків survey m4; s1v_1 нових kv-блоків не додав). Чекаємо T54 / Colab / решту S.

## 0. Стан блоків

| Блок | Стан | Коміт |
|---|---|---|
| Поправка A1 до плану (перший коміт, push) | **зроблено** | `5763b84` |
| Перевірка незакоміченої роботи; ids перебудовано без обрізання | **зроблено** | `d153fad` |
| `covariates.csv` (джерела токенів, архітектура з `config.json`), KV bytes | **зроблено** | `e3c5326` |
| `tools/kvselect/` (розділ 9 плану), тести | **зроблено** | `92be816` |
| `scripts/analyze_e13.py` (S1–S4), тести | **зроблено** | `4b94985` |
| Поправки A2, A3, A4 у `PLAN.md` (21.12) | **зроблено** | `8842de2` |
| S1-V ids: 32 вікна NTREX-128 × 8 мов × 6 моделей G | **зроблено** | `c08bac9` |
| `pass_inherited`, правило `n_ctx` A3, S1-V A4, список конфігів NTREX | **зроблено** | `d05a710` |
| E13 rel-дані (survey / T54 / Colab / інші) | **G 6/6 (по 248/248) — повний G_main; S 14/17 моделей (6 нових лише EN+UK 22/88; L3 немає); повного S немає** | — |
| Перевірка CSV (`qwen2.5-3b`, `0.5b`, зведений, `table_e13_survey` m1–m4, S-EN/UK) | **пройдено (1620 рядків, 12 моделей, G 6/6, S 14/17)** | `3fd6fae`, `721fce9`, `48f9338`, `19ee5b5`, `61e88aa`, `6a63818`, `15520ea`, `9c62ffd`, `377ab9a` + цим комітом |
| `kv_bytes_check.csv` покриття пар сітки G | **16/16 (765 блоків, усі match=True; +26 s_enuk_3b)** | `61e88aa`, `6a63818`, `15520ea`, `9c62ffd`, `377ab9a` + цим комітом |
| Розвідувальний UK/EN ratio 4-bit (`ratio_4bit/`) | **зроблено (exploratory, без вердиктів)** | `67edc07` |
| Незалежний delta-аналізатор bits + синтетика (`bits_check/`) | **зроблено; B1–B3 interim (6/6 модель/родин на обох корпусах, обертання 0–2, 48 вікон) + контраст + звірка** | `c1eaa49`, `df78f88`, `3912fed`, `18acc97`, `8e0bb9c`, `eec4e65` |
| S1/S2 на повному G (6 моделей, 8 основних мов) | **обчислено: S1 «невизначено» (4 порушення, всі Qwen); S2 «Стабільний» (21 пара, 15 stable)** | `54e536c` |
| S1-V список конфігів (A4) | **зафіксовано до NTREX: 6 моделей, 4/3/3/4/3/3 конфігів** | `54e536c` |
| S3/S4 на реальних даних | **не обчислювалися (набір S 14/17, 6 нових лише EN+UK — неповний)** | — |
| S1-V на NTREX | **обчислено на повних 160/160 (6/6 G): «невизначено» (4/4 відтворено, одна родина Qwen; c_L≤X 4/4)** | `9474c05` |

## 1. Поправка A1 і перебудова ids

- **A1** (`5763b847d2aeb3d90033a8feb567ebaeaec4ead2`) додано в кінець `PLAN.md` розділом
  `## Поправки` дослівно (текст власника від 19.12.2026), коміт окремий і запушений до
  будь-яких E13 rel-даних. Хеш A1: **`5763b847d2aeb3d90033a8feb567ebaeaec4ead2`**.
- Незакомічені ids попередньої сесії будувалися greedy-нарізкою per tokenizer group з
  обрізанням на 511 токенах (`MAX_SCORED=511`, 112 файлів `flores32e13{m,f}_*`) — це
  суперечило A1. Вони замінені (**128 файлів** `results/2026-12-20_e13/ids/flores32e13_<group>[_nobos]_<short>.ids`):
  - **ті самі 32 вікна T53** (`results/2026-11-24_agent2/H3/flores_windows_meta.json`):
    `sent_start..sent_end`, кожне речення `.strip()`, з'єднання одним пробілом; 209 речень;
    **однакові діапазони для всіх 16 мов** (8 основних + 7 розширених + `jpn_Jpan`);
  - **жодного обрізання**; для кожної пари (модель/варіант BOS, мова) у `ids_meta.json`
    записано `n_ctx = 256·ceil(max_tokens_incl_BOS/256)`;
  - 17 моделей реєстру, 7 груп токенізаторів; у `qwen` два варіанти BOS: Qwen2.5
    `151643` (файли без суфікса) і Qwen3-Base **без BOS** (`_nobos`, survey A2);
  - для Qwen3 усі три `tokenizer_config.json` перевірені: `add_bos_token=false`,
    власного `bos_token` немає (не переносилося з 8B наосліп).
- **BOS-політика** («як у T53» — рідна конвенція кожної моделі) і джерела записані в
  `scripts/e13_registry.py` та `ids_meta.json`: Qwen2.5 `151643` і EuroLLM `1` — T53
  `bos_ids`; Llama3 `128000` — survey `meta_llama3`; Gemma-2 `2` — realkv `meta_gemma-it`;
  Gemma-3 `2` — survey `meta_gemma3`; OLMo-2 `100257` — survey/B-A5; SmolLM2 `0` — H4
  `flores_smollm2_meta.json`; Qwen3-Base — `None` (survey A2).
- **Контролі:** 14 EN/UK-хешів збіглися байт-у-байт із закоміченими файлами T53 / survey /
  realkv (`qwen`, `qwen3_nobos`, `llama3`, `gemma3`, `gemma2`, `eurollm`, `olmo2`,
  `smollm2`). Додатково перевірено 33 порівняння з T54 (`flores32_qwen_*`) і Colab
  E13-L (`e13l_qwen_*`, `e13l_gemma2_*`) для всіх необрізаних мов — усі збіглися; для
  мов, які Colab обрізав (`qwen`: `ell`, `kaz`, `kat`, `hin`; `gemma2`: `kat`), наші
  файли повні й закономірно відрізняються.
- **`n_ctx` per (модель, мова)** (приклади): Qwen2.5/Qwen3 — `eng 256`, більшість мов
  `512`, `kaz 768`, `hin 1024`, `ell/kat 1280`; Llama3 — `eng 256`, `hin/kaz 768`,
  `kat 2304`; Gemma-3 — `eng 256`, решта `512`; Gemma-2 — `eng 256`, решта `512`,
  `kat 768`; EuroLLM — більшість `512`, `kaz 768`, `kat 1280`; OLMo-2 — `eng 256`,
  `ukr/bul/arb 768`, `kaz/hin 1024`, `ell 1280`, `kat 2304`; SmolLM2 — `eng 256`,
  `ukr/bul/ell/kaz/arb/jpn 1024`, `hin 1280`, `kat 2304`. Уся таблиця — в `ids_meta.json`.
- **Увага для V1:** HF `decode(encode(text))` точно збігається з текстом для 32/32 вікон
  усіх груп/мов, крім Qwen `arb_Arab` (29/32) і `hin_Deva` (18/32): різниця — у
  нормалізації/порядку Unicode-комбінацій під час декодування, не в обрізанні. Це
  залишається на гейт V1 для відповідних пар (план §3: пара, що не пройшла V1, рядків не має).
- **Розходження з B-A6, яке треба врахувати:** T54 B-A6 скорив 7 мов одним викликом з
  `n_ctx=512` (і грецьку окремо `1280`), тоді як A1 визначає `n_ctx` **на пару
  (модель, мова)** (за A1, наприклад, `eng` = 256). `tools/kvselect` онлайн тепер групує
  мови за `n_ctx` і робить окремі виклики на кожен кошик; наявні рядки T54 мають у CSV
  фактичний `n_ctx` виклику. Це винесено в питання нижче.

## 1a. Поправки A2–A4 (21.12.2026, коміт `8842de2`)

- Текст A2, A3, A4 дописано дослівно в кінець `PLAN.md` (розділ «Поправки») окремим комітом до будь-якого
  нового читання rel-рядків E13. Коміт: **`8842de22abc7d238a9a4a1ffe8a433332d63bd1e`**; sha256
  `PLAN.md`: **`3f8aea8b41b2939702abc57e1eb73649011730dac2e2286a39e124561ea325b4`**.
- **A2** (затверджена): для S3 рядок `q4_0/q4_0` на (модель, rot) — власний E13 (включно з T54) > T53 >
  survey > C5, детермінований tie-break; вибраний source/device друкується; чутливість у межах пристрою за n≥5.
- **A3**: n_ctx рядка ≥ A1 для пари (модель, мова); перевірка f16/f16 EN на двох n_ctx (відношення пулового
  NLL у [0.9999, 1.0001]), інакше рядки з іншим n_ctx перераховуються за A1. V2-lite `pass_inherited`
  успадковується за тензорним підписом GGUF і збігом f16/f16 EN+UK (байт-у-байт або відношення [0.999, 1.001]);
  для гейтів рівнозначне `pass`. `nll_base`/`nll` — пулові суми нат (Colab приводить свій CSV до цієї конвенції).
  Бюджет Kaggle GPU E13 ≤ 60 GPU-год, до двох ядер E13 одночасно. Порядок: G основні → S1-V → S EN+UK →
  розширені G → решта S → японська.
- **A4**: S1-V — перевірка S1 на відкладеному NTREX-128 (основні мови), 32 вікна з документів у порядку
  `DOCUMENT_IDS.tsv` без 24 документів H4, перші речення документа до ≥ 850 символів EN, однакові номери
  речень для мов, `.strip()`, один пробіл, BOS як A1, без обрізання. Конфігурації на модель G: f16/f16 і всі
  різні c_EN, c_L з FLORES (сітка G, X=0.5/1/2 %); список комітиться до запуску NTREX. Вердикт за клітинками
  (модель, L, X) FLORES-порушень: «відтворено» — нижня межа rel_L(c_EN) > X щонайменше в половині клітинок і
  щонайменше у двох родинах; «не відтворено» — у жодній; інакше «невизначено»; немає порушень — немає вердикту.

## 1b. S1-V ids за A4 (коміт `c08bac9`)

- Скрипт `scripts/e13_make_s1v_ids.py`; вихід `results/2026-12-20_e13/s1v/` — **40 файлів ids**
  (`ids/ntrex_s1v_<group>[_nobos]_<short>.ids`) і `meta.json` (141 КБ); уся тека 2.7 МБ, файли < 5 МБ.
  Сирий текст (для V1) — поза git: `~/tenzo-refs/datasets/ntrex128/ntrex_s1v_windows_texts.json`.
- Джерело: офіційний `MicrosoftTranslator/NTREX` (NTREX-128, newstest2019), 8 основних мов
  (`eng, deu, ukr, bul, pol, ces, tur, ell`), 8 файлів (source + 7 ref) і `DOCUMENT_IDS.tsv`; усі sha256
  звірено з офіційними константами, `eng`/`ukr`/`DOCUMENT_IDS.tsv` — з `ntrex_meta.json` H4 (збіг).
- Відбір: 123 документи в `DOCUMENT_IDS.tsv`; 24 документи H4 виключено (набір збігається з
  `ntrex_meta.json` і `ntrex_windows.csv`, 24/24); короткі документи (< 850 символів EN) пропускаються;
  вибрано перші 32 придатні документи (32 різні doc_id, `k` = 5..10 речень, EN 852..1043 символів,
  0 перетину документів з H4). Ті самі номери речень для всіх 8 мов; вікна не обрізаються.
- BOS і групи токенізаторів — як в A1: 4 групи / 5 варіантів (`qwen` з BOS 151643, `qwen_nobos` для
  Qwen3-Base за survey A2, `llama3` BOS 128000 для 3.2-3B і 3.1-8B, `gemma3` BOS 2, `eurollm` BOS 1);
  6 моделей набору G відображені в `meta.json` (`models.<slug>.ids_files`, `n_ctx`). HF decode exact
  **32/32** на всіх 40 файлах.
- `n_ctx` за A1 (найменше кратне 256, що вміщує найдовше вікно з BOS), окремо для NTREX:
  `eurollm`: eng 256, решта 512; `gemma3`: eng 256, решта 512, ell 768; `llama3`: eng 256, deu/ces/tur/ukr 512,
  bul/pol/ell 768; `qwen`/`qwen_nobos`: eng 256, deu/ces/tur 512, ukr/bul/pol 768, ell 1280.
  Це **інші** значення, ніж FLORES A1 (напр. eurollm eng 512 у FLORES, 256 у NTREX; qwen ukr 512 → 768),
  тому `analyze_e13.py` має окремий `--s1v-meta` для NTREX-рядків.

## 2. Covariates і KV bytes

- `results/2026-12-20_e13/covariates.csv` (35 рядків) перевірено й перезібрано:
  - **архітектура з `config.json`**: `n_layer`, `n_kv_head`, `head_dim` звірено з
    локальними `config.json` усіх 35 моделей; додано `arch_source` і
    `config_sha256_16` на кожен рядок; `params`, `qk_norm`, `qkv_bias` — з safetensors
    header (EuroLLM-1.7B — з локального `pytorch_model.bin`, shapes only).
  - **кожне число токенів — з посиланням на перевірене джерело** (`tokens_source`,
    `tokens_scope`, `tokens_note`): Qwen2.5 — arXiv:2412.15115 (18T, **family-level**,
    per-size не вказано); Qwen3 — власні model card кожного розміру (36T, 119 мов,
    **family-level**); Llama 3.2 — офіційний GitHub MODEL_CARD.md (**up to 9T**, верхня
    межа); Llama 3.1 — офіційний GitHub MODEL_CARD.md (~15T); Gemma 3 — власні картки
    (1B 2T, 4B 4T, 12B 12T — pretraining бази для IT); Gemma 2 — arXiv:2408.00118 (8T/13T);
    EuroLLM-1.7B — arXiv:2409.16235 (4T), EuroLLM-9B — arXiv:2506.04079 (~4T);
    OLMo-2-1B — картка (Stage 1 4T + Stage 2 50B = 4.05T), OLMo-2-7B — arXiv:2501.00656
    (total 4.05T; 3.90T stage 1 + mid-training); SmolLM2-1.7B — картка 11T; Spectra —
    arXiv:2407.12327 (300B); BitNet — arXiv:2504.12285 (4T).
  - **`unknown`** (у S3 виключаються): Mistral-7B-v0.3 (картка не вказує), MamayLM /
    BgGPT / Lapa (continued pretraining від Gemma-2/3; у картках лише обсяг
    донавчання, загальна кількість не вказана; базові числа наведено в `tokens_note`).
  - Застереження family-level/upper-bound для Qwen2.5, Qwen3 і Llama 3.2 мають перейти в
    текст S3 і не подаватися як точні per-model числа.
- `kv_bytes_per_model.csv` — формула плану для всіх 16 пар (4 типи × 4 типи) на моделях.
- `kv_bytes_check.csv` — звірка з `llama_kv_cache ... KV buffer size` у закомічених
  журналах (T53, T54, survey, Colab): **180 блоків, усі 180 match=True**, покрито **8 з
  16 пар**: `f16/f16`, `q8_0/q8_0`, `q8_0/q4_0`, `q4_0/q8_0`, `q4_0/q4_0`, `q4_0/f16`,
  `f16/q4_0`, `q5_1/q5_1`. Усі 6 пар сітки C покрито; **8 пар сітки G чекали журналів
  E13** (на 22.12 закрито survey m1: усі 16 пар, див. 3.4): `f16/q8_0`, `q8_0/f16`, `f16/q5_1`, `q5_1/f16`, `q4_0/q5_1`, `q5_1/q4_0`,
  `q8_0/q5_1`, `q5_1/q8_0`. `scripts/analyze_e13.py` перед будь-яким вердиктом **assert'ить**
  `match=True` для кожної пари (K,V), що входить у вхідні рядки (інакше —
  `SystemExit` із переліком відсутніх пар); покрито тестом. Це не дає «pending» парам
  пройти мовчки.
- `scripts/e13_fetch_configs.py` переписано як чистий хелпер для `~/tenzo-refs/hf-e13/`
  (без зміни чужих тек/ваг; ваги не завантажуються).

## 3. `tools/kvselect/` і `scripts/analyze_e13.py`

### 3.1 `tools/kvselect/` (розділ 9 плану; коміт `92be816`)

- Офлайн: CSV розділу 6 **+ `n_ctx`** (додано в `FIELDS`), Парето-фронт, три режими
  вибору (якість / пам'ять / розрив) з прапорцями `-ctk`, `-ctv`, `-fa on` та env
  `LLAMA_ATTN_ROT_DISABLE=1` для rot off; гейти V1/V2-lite (не-pass рядки не входять;
  `--allow-na-v2lite` — окремо й вимкнено за замовчуванням); захист від змішування
  пристроїв/ваг і дублікатів. Виправлено семантику fallback: `f16/f16` не змагається як
  кандидат за байтами, а повертається з `fallback=True`, якщо жодна квантована
  конфігурація не задовольняє умову; у `Choice.as_dict` додано `n_ctx_by_lang`.
- Онлайн: сітки C (11) і G (31), перевірка журналу обертання (`force disabled` +
  `n_rot_k/v=0` для rot off; відсутність `force disabled` для rot on); **групування мов
  за `n_ctx`**, обчисленим з файлів ids (A1: `n_ctx` на пару модель-мова), виклик скорера
  на кожен кошик; `n_ctx` пишеться в рядок.
- Адаптери: `from_realkv_table` читає 36-колонкову таблицю T53 **і** `table_survey.csv`
  (той самий формат), автоматично визначає `rot=off` за суфіксом `-norot` у backend і
  прибирає суфікс з `device`; CSV розділу 6 (`T54`, майбутній Colab) читаються
  `core.load_rows` (повні коди мов нормалізуються: `eng_Latn` → `eng`, `en` → `eng`).
- Тести: `cd tools/kvselect && PYTHONDONTWRITEBYTECODE=1 python3 -m pytest -q` — **25
  passed** (`test_kvselect.py`): синтетика (усі режими, нічиї, гейти, ротації, fallback,
  cross-device, адаптер survey-style, онлайн з фейковим скорером і перевіркою журналу) і
  **рядки T53 для Qwen2.5-1.5B** (Q8_0, CPU, `flores32`, 7 конфігурацій): ручний
  розрахунок збігається (`q8_0/q4_0` UK hi 0.717, bytes 11648; `q8_0/q8_0` UK R hi 0.411;
  вибір при X=0.5/1/2, memory 12000/5000, gap Y=0.5/0.4).

### 3.2 `scripts/analyze_e13.py` (S1–S4; коміт `4b94985`)

Реалізовано за розділом 8 плану на CSV розділу 6 (+`n_ctx`), без запуску моделей:

- **S1**: для моделей набору G (і окремо набору L) та основних мов, `c_EN = c*({EN}, X)`,
  `c_L = c*({L}, X)`, порушення — нижня межа 95% CI `rel_L(c_EN) > X`; «підтверджено» —
  порушення щонайменше у двох моделях **різних родин** (Qwen2.5/Qwen3 — одна родина,
  Llama, Gemma, EuroLLM окремі) хоч при одному X; «спростовано» — лише за повного
  покриття очікуваних клітинок і відсутності порушень; інакше «невизначено». Описово:
  частка клітинок з порушенням, `bytes(c_L)/bytes(c_EN)`, чи відрізняються `c_EN`/`c_L`
  прапорцем обертання. Для набору L — основні 8 мов; розширені/японська не входять у
  вердикт (японська — one-off, §11). Відсутні моделі/мови не дають «спростовано».
- **S2**: для кожної пари (модель, L) шкідливі конфігурації — рядки (rot,K,V) з
  `rel_EN_lo > 0.5 %` (on/off — окремі конфігурації, як у §2); за ≥3 таких:
  `m_L = median(rel_L/rel_EN)`, leave-one-config-out MAE_rel, клас `stable` (≤0.25),
  `unstable` (>0.5), `middle`; вердикт за частками 2/3 і 1/2. Описово —
  `m_L(on)` vs `m_L(off)` та парні on/off тієї самої (K,V).
- **S3**: Spearman ρ між `log(tokens/params)` (з `covariates.csv`; `unknown` виключено) і
  `rel_EN` при `q4_0/q4_0`, окремо rot on/off; так само для `R_UK`; бутстреп по моделях
  10 000, seed 0; ρ з CI; критерій «узгоджується з літературою» — нижня межа CI ρ > 0 для
  `rel_EN` хоч в одному rot-режимі. Пише device/source кожної моделі, застереження §11,
  окремо описово розбиття за `qk_norm` і одно-пристроєву чутливість (n≥5) як допоміжну.
  **Правило вибору рядка (запропонована A2, див. §5)** зафіксовано в коді до будь-якого
  реального S3: власний рядок E13 / T54 B-A6 > T53 > survey > C5, детермінований tie-break.
- **S4**: таблиця й рисунок (PNG/PDF, коли запускати на даних) для `q8_0/q4_0` і
  `q4_0/q4_0` (on/off) проти `κ_L` (базовий NLL на символ при `f16/f16`), fertility
  (токенів/символ; токенів/речення за 209 речень A1), алфавіту й родини мови; японська —
  `one_off=True` окремим рядком/позначкою.
- **Одиниці `nll_base`/`nll`:** T54 B-A6 п.5 фіксує **пулові суми** NLL, а Colab
  `scripts/e13_large_table.py` пише **середнє на токен** (`B.sum()/N.sum()`).
  `analyze_e13.py` приймає `--nll-units` (одне значення на всі `--csv` або по файлу),
  типово `pooled`; детекція конвенції за `nll_base/n_tokens` **голосно падає**
  (`ValueError`, без мовчазної корекції) при розбіжності; перевірено тестом, що
  `pooled` і `per_token` після правильної декларації дають однакові `rel`, `dnll_char` і
  `κ_L`. На `rel`, `dnll_char`, `R` вердикти S1–S3 від конвенції не залежать.
- **Гейти:** `v1` і `v2lite` pass/passed/true/1/yes/ok, а з поправкою A3.2 також точне `pass_inherited`
  (рівнозначне pass, позначене в таблицях); довільне «inherited…» або `not_run` не вважаються pass (план §11).
- **Тести (на 19.12; оновлено в 3.2a до 43 passed):** разом з kvselect **36 passed**: `tools/kvselect/tests/test_analyze_e13.py` —
  синтетика (S1 підтверджено/спростовано/невизначено, родини, S2 стабільний/нестабільний
  і границі 0.25/0.5, частки 2/3 і 1/2, ротаційне описове, S3 ρ=1 з CI>0 і виключення
  `unknown`, S4 κ/fertility/one-off для pooled і per-token, голосний assert при
  невідповідності одиниць, перевірка kv-bytes пар, гейти, CLI) і **рядки T53 для
  Qwen2.5-1.5B** (Q8_0 CPU `flores32`: `c_EN` при X=0.5 — `q8_0/q4_0` 11648 B,
  `rel_UK_lo = 0.300204 ≤ 0.5` → порушення немає; `bytes(c_L)/bytes(c_EN)=15232/11648`;
  S2 UK: 3 шкідливі конфігурації `q4_0/*`, `m_UK = 1.29510`, `MAE_rel = 0.005894`,
  клас stable; це перевірка арифметики, не вердикт E13).

### 3.2a Оновлення 21.12.2026 (коміт `d05a710`)

- **`pass_inherited`**: `core.PASS_INHERITED` приймається гейтами нарівні з `pass`; позначається в таблицях
  (`v2lite`/`v2lite_inherited` у `s3_models.csv`, `s4_table.csv`, `s2_pairs.csv`, `gate_info`; у `kvselect`
  `Choice.as_dict` має `v2lite`/`v2lite_inherited`).
- **Правило `n_ctx` A3**: `core.n_ctx_rule` перевіряє `n_ctx >= A1` для (модель, мова) за `ids_meta.json`;
  перевірка f16/f16 EN на двох різних `n_ctx` (одна модель/ваги/пристрій; відношення пулового NLL у
  [0.9999, 1.0001]); при провалі рядки з `n_ctx` відмінним від A1 відхиляються
  (`n_ctx_check_failed_recompute_per_a1`). Legacy T53/survey/C5 без `n_ctx` приймаються як legacy (лічильник
  у звіті). Для NTREX-рядків `--s1v-meta` за замовчуванням `s1v/meta.json` (окремі n_ctx), для FLORES —
  `--a1-meta` `ids_meta.json`.
- **S1-V A4**: `evaluate_s1v(...)` бере клітинки FLORES-порушень з `evaluate_s1`; на NTREX перевіряє
  `rel_lo(c_EN) > X` і (описово) `rel_hi(c_L) ≤ X`; вердикти `відтворено` / `не відтворено` / `невизначено` /
  `немає порушень`. Правила, зафіксовані в коді/виводі списку: «щонайменше половина» = `2·n_rep ≥ n`;
  відсутні NTREX-клітинки входять у знаменник для «відтворено» і блокують «не відтворено»; якщо FLORES-порушення
  лише в одній родині, «відтворено» недосяжне за буквою A4. Матриця для NTREX: кожен конфіг зі списку моделі
  на всі 8 основних мов; device/weights мають збігатися з FLORES-рядками. V2-lite NTREX успадковує статус
  моделі з FLORES-фази (доказ A3.2 — на FLORES f16/f16 EN/UK), це записано в нотатках списку.
- **Команда списку конфігів**: `python3 scripts/analyze_e13.py --csv <FLORES.csv> --print-s1v-configs
  [--s1v-configs-out <file>]` друкує JSON з конфігами на модель (f16/f16 + всі різні c_EN, c_L, прапорці
  llama.cpp) і клітинками порушень. У normal-режимі `--ntrex-csv <CSV>` додає `S1V` у `verdict_e13.json` і
  `s1v_cells.csv`; kv-bytes перевіряється і для NTREX-груп.
- **Тести**: `tools/kvselect` + `test_analyze_e13.py` — **43 passed** (додано `pass_inherited`, A3 `n_ctx` і
  перевірку двох n_ctx, 4 вердикти S1-V, список конфігів і CLI, різниця FLORES/NTREX n_ctx).

### 3.3 Стан вхідних гілок (читано лише через `git show`/`git fetch`, не редаговано; оновлено 22.12 06:40)

- **survey**: дані survey-сесії — у гілці **`agent2/2026-12-20-e13`**; на `origin` з'явилась 21.12 ~23:11
  (на 22.12 06:37 `4e4a9f5`). Старі дані: `results/2026-12-19_survey/table_survey.csv` у
  36-колонковому форматі T53 (646 рядків даних, включно з `norot2`; не CSV розділу 6); адаптер
  `from_realkv_table` його читає. Нова E13-GPU частина: `PLAN_REF.md` (план E13 з `8842de2`, sha256
  звірено), `SURVEY_AMENDMENT.md` (S-A1 і S-A2; `source=e13_survey`, `device=cuda: CUDA0`, пулові суми,
  повний V2-lite без успадкування; V1 Qwen `arb`/`hin` — `hf_decode_exact` 29/32 і 18/32, не гейт),
  `survey_models.json`, копія ids A1, 6/6 HF-еталонів у `results/2026-12-20_e13_gpu/hfref/`, збірка
  `tenzo-e13-build` (0.5559 GPU-год). **m1 завершено** (Qwen2.5-1.5B, 1.0754 GPU-год), **m2 завершено**
  (Qwen3-1.7B-Base + Llama-3.2-3B, 1.7073 GPU-год), **m3**: Gemma-3-4B-PT G_main пройшла гейти
  (+248 рядків), EuroLLM-1.7B впав до даних (у job-спеці не було приватного датасету; виправлено в m4),
  4836.2 с = 1.3434 GPU-год; разом зі збіркою й невдалими запусками 4.7426 GPU-год із ≤ 60. Закомічено
  `table_e13_survey.csv` (**1488 рядків**, 6 моделей), `gates_summary.json` (6 моделей усі pass),
  `kv_bytes_check.csv` (429 блоків), validation V2-lite для 6 моделей, `kernel_meta_m1/m2/m3/m4.json`; усі
  гейти pass. **m4 завершено** (`4e4a9f5`, 22.12 06:37): EuroLLM-1.7B + Llama-3.1-8B, 1.6268 GPU-год,
  +496 рядків; **G_main 6/6**. `ed9d2ea` (07:16): підготовка S1-V (jobs, шаблон, ingest; копія наших `s1v/`).
  **`e20bd2f` (09:04): s1v_1 COMPLETE** — qwen2.5-1.5b (4 конфіги × 8 мов = 32 рядки) + qwen3-1.7b-base
  (3 × 8 = 24), 56 рядків, 0.3067 GPU-год, усі гейти pass. **`94073e4` (09:35): s1v_2 COMPLETE** — llama-3.2-3b
  (3 × 8 = 24) + gemma-3-4b-pt (4 × 8 = 32), +56 рядків (разом 112), 0.3896 GPU-год, усі гейти pass.
  **`87e78c6` (10:14): s1v_3 COMPLETE** — eurollm-1.7b (3 × 8 = 24) + llama-3.1-8b (3 × 8 = 24), +48 рядків
  (разом **160, 6/6 G, 160/160**), 0.3648 GPU-год, усі гейти pass; `table_e13_s1v.csv` окремо від FLORES.
  **`0f8b69e` (12:05): s_enuk_1 COMPLETE** — Qwen3-0.6B-Base + Llama-3.2-1B, grid C × EN/UK (11 конфігів × 2 мови = 22
  рядки на модель, +44; разом 1532 рядки, 8 моделей), 0.1742 GPU-год, усі гейти pass; `s_enuk_2` (Qwen3-4B-Base +
  SmolLM2-1.7B) наступний.
  Далі s1v_3, S-додаткові EN+UK, розширені G, решта S, японська.
- **T54** (`claude/2026-12-19-ggmlbridge`, `f0dc473`, 22.12 01:24): `scripts/ggmlbridge_e13_csv.py` пише
  CSV розділу 6 + `n_ctx` (28+1 колонок), конвенції — пулові суми. B-A7: Qwen2.5-0.5B перенесено на Kaggle T4;
  обидва ядра E13 (3B і 0.5B) завершились (1846.2 с і 1437.7 с). **CSV у гілці:** `e13_rows_qwen2.5-3b.csv`
  (`46bcd17`), `e13_rows_qwen2.5-0.5b.csv` і зведений `e13_rows.csv` (`1eae5f0`; 176 рядків = 0.5b + 3b,
  один заголовок, 88 на модель); обидва — 11 конфігурацій сітки C × 8 основних мов, `n_ctx` 512/1280,
  перевірено в 3.4. Гілка також має OLMo-2-1B rot-off/W1 і скрипт G4 top-up, це поза E13 CSV.
- **Colab** (`claude/2026-12-19-colab`, `bb12343`, 22.12 01:34): `table_e13_large.csv` ще не закомічено
  (ВМ не запускалась; додано лише `scripts/colab/handover/alloc_loop.sh`). E13L-A3 у `PLAN_E13L.md` і `scripts/e13_large_table.py` тепер: пулові суми
  `nll_base`/`nll` (A3.3), `v2lite = pass_inherited` лише за умовами A3.2 (з перевіркою підпису GGUF і
  f16/f16 EN/UK), перевірка A3.1 на A100 — у `meta.json`, не окремим рядком CSV. Його ids з обрізанням
  (qwen `el/kk/ka/hi`, gemma2 `ka`) A1 відкидає; наші необрізані ids для решти мов з ним збігаються.

## 3.4 Перевірка вхідних CSV (оновлено 22.12.2026, без вердиктів)

- Додано `scripts/e13_check_input.py` — перевірка CSV розділу 6 + `n_ctx` без обчислення вердиктів:
  заголовок/порядок колонок, дублікати, гейти V1/V2-lite (з A3.2 `pass_inherited`), одиниці `nll` A3.3,
  арифметика `rel`/`dnll_char`/CI/`R`, `bytes_per_token` за `kv_bytes_per_model.csv`, правило `n_ctx` A3.1,
  покриття пар `kv_bytes_check.csv` і покриття моделі за її набором (G → сітка G × основні; S → сітка C ×
  основні; L → сітка C × усі 16), плюс стислий підсумок `gates_*.json` виконавця.
- **`e13_rows_qwen2.5-3b.csv`** (`claude/2026-12-19-ggmlbridge`, коміт `46bcd17`, гілка на момент перевірки
  `f659c4e`; sha256 CSV `e4ffcb84ed7a1edad5f3d0b9c1138c07f5116922f6952d819cd870fa296ef118`; gates JSON
  sha256 `fe9bac1878bceef33c9cc0c2048070ac2556c20b7ccd8457bf34e41fc4d431da`). Повний звіт перевірки:
  `results/2026-12-20_e13/input_checks/qwen2.5-3b_2026-12-21.json`.
  - **Формат:** 88 рядків, 29 колонок (рівно розділ 6 + `n_ctx` у кінці, порядок збігається), 0 дублікатів;
    моделі `qwen2.5-3b`, ваги `Q8_0`, пристрій `cuda: CUDA0 (Tesla T4)`, source `ggmlbridge B-A6`;
    мови 8 основних (`eng,deu,ukr,bul,pol,ces,tur,ell`), 11 конфігурацій сітки C (f16/f16 + 5 пар × on/off);
    по 8 рядків на конфігурацію; `n_ctx` 512 для 7 мов і 1280 для `ell`.
  - **Гейти:** V1 `pass` 88/88; V2-lite `pass` 88/88 (успадкованих немає). `gates_qwen2.5-3b.json`:
    V1 усі pass; V2-lite `status=pass` (усі перевірки a–e ok: EN PPL 19.30, UK 8.39, determinism
    byte-identical, HF base 0.990/0.996, GGUF audit ok); `rotation_log_check` ok для on/off × main7/el
    (off — `force disabled` ×6, `n_rot_k/v = 0`; on — `n_rot_k=128/n_rot_v=64` для квантованих);
    `base_f16_on_vs_off` byte-identical; `n_ctx_check` 512 vs 1280: відношення 1.0 (on/off, вікна 0–7 і всі
    32); `absent_rows=[]`.
  - **`nll`/арифметика/байти:** медіана `nll_base/n_tokens` ≈ 2.67 → **pooled** (A3.3 ok); розбіжностей
    `rel` з `(nll−nll_base)/nll_base`, `dnll_char`, порядку CI, `R = rel_L − rel_EN` — **0**; усі
    `bytes_per_token` збігаються з формулою `kv_bytes_per_model.csv` (0 розбіжностей).
  - **A3 `n_ctx`:** 0 відхилених рядків; 512 ≥ A1 для main7, 1280 ≥ A1 для `ell`. У самому CSV є один
    рядок EN (n_ctx 512, main7-виклик); EN при n_ctx 1280 є лише в журналі/`gates_json` (`n_ctx_check` 1.0),
    тому `core.n_ctx_rule` на CSV дає `checks=[]` (not_applicable), але порушень немає; перевірку A3.1
    підтверджує `gates_qwen2.5-3b.json`.
  - **kv_bytes:** 24/24 блоки `kv_bytes` у gates JSON ok (макс. відхилення 0.0045 MiB); усі 6 пар сітки C
    мають `match=True` у `kv_bytes_check.csv`; 8 пар сітки G на момент перевірки 3b ще не мали
    `match=True` (закрито survey m1 нижче: 16/16).
  - **Покриття (без вердиктів):** `qwen2.5-3b` (набір S) — 11/11 конфігурацій і 8/8 мов, 88/88 очікуваних
    клітинок сітки C × основні; це повне покриття **цієї моделі**, але **набір S неповний** (немає решти
    моделей S, зокрема всіх моделей G), тому S1–S4 не обчислювались. На момент перевірки набір G був
    відсутній; S1-V — без FLORES G і NTREX-рядків.
- **`e13_rows_qwen2.5-0.5b.csv`** (`claude/2026-12-19-ggmlbridge`, коміт `1eae5f0`, гілка на момент перевірки
  `189cd54`; sha256 CSV `2509e2b643c25962ca125225f2b5721ddbeb28b3de66a5fb399bd52fab7e503f`; gates JSON sha256
  `70e1e75c43658085840c3d3ec5e22416cd1b16bcd226192fca17c39c4a290e3d`). Звіт:
  `results/2026-12-20_e13/input_checks/qwen2.5-0.5b_2026-12-21.json`.
  - **Формат і гейти:** 88 рядків, 29 колонок (порядок збігається), 0 дублікатів; `qwen2.5-0.5b`, `Q8_0`,
    `cuda: CUDA0 (Tesla T4)`, source `ggmlbridge B-A6`; 8 основних мов × 11 конфігурацій сітки C;
    V1 88/88 pass, V2-lite 88/88 pass (не успадкований). `gates_qwen2.5-0.5b.json`: V2-lite `pass`
    (EN PPL 24.46, UK 15.77; determinism byte-identical; HF base 1.0012/1.0023; GGUF audit ok);
    rotation_log_check і base_f16_on_vs_off ok; `n_ctx_check` 512 vs 1280 = 1.0 (on/off, 0–7 і всі 32);
    kv_bytes 24/24 ok (макс. 0.0049 MiB); `absent_rows=[]`.
  - **`nll`/арифметика/байти:** медіана `nll_base/n_tokens` ≈ 3.16 → pooled (A3.3 ok); 0 розбіжностей
    `rel`/`dnll_char`/CI/`R`; `bytes_per_token` = `kv_bytes_per_model.csv` (0 розбіжностей); усі 6 пар
    сітки C мають `match=True`; A3 `n_ctx` — 0 відхилених рядків (512 ≥ A1 main7; 1280 ≥ A1 ell; два-n_ctx
    перевірка підтверджена gates JSON, `checks=[]` у CSV через один EN-кошик 512).
- **Зведений `e13_rows.csv`** (`1eae5f0`; sha256 `a1b30760ea35537269804b1d2f1497ccb45c070495b041a0abd4eeb5ba2f83ad`):
  176 рядків, 29 колонок, 0 дублікатів; **байт-у-байт = `e13_rows_qwen2.5-0.5b.csv` + `e13_rows_qwen2.5-3b.csv`**
  (заголовок один, порядок 0.5b → 3b); обидві моделі проходять перевірки (звіт
  `input_checks/e13_rows_combined_2026-12-21.json`). Це 2 з 17 моделей набору S; на момент перевірки
  набір G був відсутній (див. 3.4 нижче: G 1/6) → вердиктів немає.
- **`table_e13_survey.csv`** (m1; `agent2/2026-12-20-e13`, коміт `0854ac3`, гілка на момент перевірки та
  сама; sha256 CSV `65a75b5f4fe78ae9ad791ee2265f702a52bf88853d84f6c569139f12240f81c7`;
  `gates_summary.json` sha256 `2f215c75971fd13bac62297ce100d662193ecb1cd350c5227debc5baa1c470be`;
  `validation/v2lite_qwen2.5-1.5b.json` sha256 `87bd145956350e8c1a7ec6c978275357e824581ca6383d5e988399d8c802478b`;
  `kv_bytes_check.csv` sha256 `94c3922283b883a955ac85e6e8de038860f9f0a9c02e36c04174923cd34adfa2`). Звіт:
  `results/2026-12-20_e13/input_checks/table_e13_survey_m1_2026-12-22.json`.
  - **Формат:** 248 рядків, 29 колонок (порядок розділ 6 + `n_ctx`), 0 дублікатів; `qwen2.5-1.5b`,
    `Q8_0`, `device=cuda: CUDA0`, `source=e13_survey`; 8 основних мов × 31 конфігурація сітки G
    (по 8 мов на конфігурацію); `n_ctx`: eng 256, main6 512, ell 1280 — точно A1.
  - **Гейти:** V1/V2-lite `pass` 248/248 (не успадкований). `gates_summary.json`: V1 16 мов true;
    V2-lite `pass`, усі a–e true; `v2lite_qwen2.5-1.5b.json` status pass (EN PPL 18.95, UK 9.14,
    determinism ratio 1.0, HF base 0.9993/1.0007, rot on/off, GGUF audit). `kernel_meta_m1.json`:
    `nctx_check` 256 vs 1280 — pooled ratio 1.0, max |ΔNLL| 0.0, passed=true.
  - **`nll`/арифметика/байти:** медіана `nll_base/n_tokens` ≈ 2.65 → pooled (A3.3 ok); 0 розбіжностей
    `rel`/`dnll_char`/CI/`R`; `bytes_per_token` = `kv_bytes_per_model.csv` (0 розбіжностей);
    A3 `n_ctx` — 0 відхилених рядків; 16/16 пар сітки G мають `match=True` у `kv_bytes_check.csv`
    (99 нових блоків survey m1). Коміт `0854ac3` виправляв EN-базу в `R`; арифметика на закоміченому
    CSV уже узгоджена (0 розбіжностей). Короткі коди мов (`eng`, `deu`…) у survey та повні (`eng_Latn`)
    у T54 обидва нормалізуються `core.norm_lang`; §6 плану форму коду не фіксує.
  - **Покриття (без вердиктів):** `qwen2.5-1.5b` (набори G і S) — повне G_main 248/248 (31 × 8); оскільки
    всі 11 конфігурацій сітки C входять у 31 конфігурацію сітки G, це водночас повне C_main (11 × 8), тому
    це **1 з 6** моделей G і **3 з 17** моделей S на сітці C × основні (разом із `qwen2.5-0.5b`,
    `qwen2.5-3b`). Повного G/S ще немає → вердиктів S1–S4/S1-V немає.
- **`table_e13_survey.csv` (m2, після ingest `d58d60e`; 744 рядки)** — додано `qwen3-1.7b-base` і
  `llama-3.2-3b` (G_main, по 248 рядків; разом 3 моделі). sha256 CSV
  `788667d81ec3d83735d2257438f9db7a8f3c0825cf833d93471c154607951f7e`; `gates_summary.json` sha256
  `12eaa2881677e8f68d1a82d1347088e6b5a8cf2d3b270b609bef13ccf4fba934`; survey `kv_bytes_check.csv` sha256
  `1132607fc01988d07ab21b76e3baaf22a87d9ef880f14cae7c7f93337e0764bc`; validation V2-lite qwen3 sha256
  `90166fbcb5a8893c48eefe9139f2130e8dbe8339d8137cc74fc929c2bf0ba1f0`, llama3 sha256
  `4ba1eb3a2ce1b6c94f856dade169ed9abf0cdaa84045330a0831aefa01f45b40`. Звіт:
  `results/2026-12-20_e13/input_checks/table_e13_survey_m2_2026-12-22.json`.
  - **Формат/арифметика:** 744 рядки, 29 колонок (порядок ok), 0 дублікатів; 3 моделі × 8 основних мов ×
    31 конфігурація сітки G; `n_ctx` точно A1; V1/V2-lite pass 744/744; pooled nll (медіана 2.44);
    0 розбіжностей `rel`/`dnll_char`/CI/`R`; `bytes_per_token` = формула; 16/16 пар `match=True`.
  - **Гейти:** `gates_summary.json`: для всіх трьох моделей V1 16 мов true, V2-lite `pass`, a–e true.
    `qwen3-1.7b-base`: EN PPL 19.77, UK 5.97, HF ratio 1.0003/1.0040; `llama-3.2-3b`: EN PPL 16.27,
    UK 10.98, HF ratio 0.9987/0.9988; determinism ratio 1.0, rot on/off/logs ok; A3.1 two-n_ctx на
    пристрої T4 підтверджено в `kernel_meta_m1.json` (ratio 1.0).
  - **Покриття (без вердиктів):** тепер **3 з 6** моделей G (усі три — по 248/248 G_main) і **5 з 17**
    моделей S на сітці C × основні (додано `qwen3-1.7b-base`, `llama-3.2-3b`; оскільки G_main містить усі
    11 конфігурацій сітки C, обидві моделі повні й на C_main). Повного G/S ще немає → вердиктів
    S1–S4/S1-V немає.
- **`table_e13_survey.csv` (m3, після ingest `d623b17`; 992 рядки)** — додано `gemma-3-4b-pt`
  (G_main, 248 рядків; разом 4 моделі). sha256 CSV `def794ee806f7bd72655d177d51b5ef95eadd63048456d465ebc18e5cac87bed`;
  `gates_summary.json` sha256 `dcc319573b2270386b6bc14841197ae7a9fbaa0c7254d9848abdbf9d0f3117ab`;
  survey `kv_bytes_check.csv` sha256 `0e529f1b3390128200f0253f28574dc67fa9e704cf5f178a77557e9aa13c51e5`
  (329 блоків); validation V2-lite gemma-3-4b-pt sha256 `c2b2216c0c59f2e93c6c72f4b2e9739588f0d4b73f8b5eb83957e8836794dbd9`.
  Звіт: `results/2026-12-20_e13/input_checks/table_e13_survey_m3_2026-12-22.json`.
  - **Формат/арифметика/гейти:** 992 рядки, 29 колонок (порядок ok), 0 дублікатів; 4 моделі × 8 основних
    мов × 31 конфігурація сітки G; `n_ctx` точно A1; V1/V2-lite pass 992/992; pooled nll (медіана 2.42);
    0 розбіжностей `rel`/`dnll_char`/CI/`R`; `bytes_per_token` = формула; 16/16 пар `match=True`.
    `gates_summary`: усі 4 моделі V1 16 мов true, V2-lite pass, a–e true; validation gemma-3-4b-pt status
    pass; `kv_bytes_check.csv` додав 66 нових блоків Gemma-3-4B (офлайн-перевірка 66/66 match=True).
  - **Покриття (без вердиктів):** **4 з 6** моделей G (`qwen2.5-1.5b`, `qwen3-1.7b-base`, `llama-3.2-3b`,
    `gemma-3-4b-pt`) і **6 з 17** моделей S на сітці C × основні (додано `gemma-3-4b-pt`; G_main містить усі
    11 конфігурацій сітки C). Повного G/S ще немає → вердиктів S1–S4/S1-V немає.
- **`table_e13_survey.csv` (m4, після ingest `4e4a9f5`; 1488 рядків)** — додано `eurollm-1.7b` і
  `llama-3.1-8b` (G_main, по 248 рядків; разом 6 моделей). sha256 CSV
  `0b6f32e4b34fc6b5e8a0e6b9df9c0d7268539c6c6a378ef9ccf18f148715df14`; `gates_summary.json` sha256
  `bf954fb3132940a9883b8fa2af7fe80d5bfffffc07a74e7bcd5bcb4c21e0ab8a`; survey `kv_bytes_check.csv` sha256
  `6496b852dd5c82dd948f02f3db88cca3d55759e90b3ebe78480abd4c927afe1a` (429 блоків); validation V2-lite
  eurollm-1.7b sha256 `1e427f48cbc313e372939745a10795b9cc73083b9e515e79d6f3e0bbdb26a981`, llama-3.1-8b sha256
  `49aeaf62a2cf83afb5c34dd5e426f80ff76d225c7b9f8076867ead7e18c427ac`. Звіт:
  `results/2026-12-20_e13/input_checks/table_e13_survey_m4_2026-12-22.json`.
  - **Формат/арифметика/гейти:** 1488 рядків, 29 колонок (порядок ok), 0 дублікатів; 6 моделей × 8 основних
    мов × 31 конфігурація сітки G; `n_ctx` точно A1; V1/V2-lite pass 1488/1488; pooled nll (медіана 2.44);
    0 розбіжностей `rel`/`dnll_char`/CI/`R`; `bytes_per_token` = формула; 16/16 пар `match=True`.
    `gates_summary`: усі 6 моделей V1 16 мов true, V2-lite pass, a–e true; validation eurollm-1.7b і
    llama-3.1-8b status pass (EN PPL 17.0778/14.2890, UK 11.4402/9.0082; HF base 1.00218/1.00186 EN,
    1.00103/1.00058 UK; determinism 1.0; rot on/off ok; GGUF audit ok). `kv_bytes_check.csv` додав 100 нових
    блоків (EuroLLM 34, Llama-3.1-8B 66; у нашому зведеному файлі тепер 609 рядків), 100/100 match=True.
  - **Покриття (без вердиктів):** **6 з 6** моделей G на G_main (по 248/248) — **набір G на основних мовах
    повний**; **8 з 17** моделей S на сітці C × основні (додано `eurollm-1.7b`, `llama-3.1-8b`; G_main містить
    усі 11 конфігурацій сітки C). Набір S неповний → вердиктів S3/S4/S1-V немає. Оскільки G повний, S1/S2 і
    список конфігів S1-V дозволені й обчислюються наступним блоком.
- **`s1v/table_e13_s1v.csv` (s1v_1, `agent2/2026-12-20-e13@e20bd2f`, 56 рядків) — часткова перевірка без вердикту.**
  sha256 CSV `fc63c782e80da13f171084aae45a49082737d0e7d4014befca8b5a2960439943`; `s1v/gates_summary.json`
  sha256 `c51696e51d438a4cf3a1ccbb83e0a876570a5cbae756c57b6570830f3ed9d5d8`; обидва `v1_*_ntrex.json` однакові
  (qwen-група) sha256 `343e7d5c…`. Звіт: `input_checks/table_e13_s1v_1_2026-12-22.json`.
  - **Формат/арифметика:** 56 рядків, 29 колонок (порядок ok), 0 дублікатів; моделі `qwen2.5-1.5b`
    (4 конфіги × 8 мов = 32) і `qwen3-1.7b-base` (3 × 8 = 24); source `e13_s1v`, device `cuda: CUDA0`,
    Q8_0; мови — всі 8 основних; `n_ctx` за A1/S1-V meta (eng 256; deu/ces/tur 512; bul/pol/ukr 768; ell 1280);
    V1/V2-lite pass 56/56; pooled nll (медіана 2.43); 0 розбіжностей `rel`/`dnll_char`/CI/`R`;
    `bytes_per_token` = формула; 5/5 використаних пар `(K,V)` покриті `match=True` (нових kv-блоків не додано).
    Конфіги кожної з двох моделей точно збігаються з замороженим `s1v/configs.json@54e536c`.
  - **Гейти:** `s1v/gates_summary.json` — V1 8/8 мов true, `v2lite=pass` (модельний статус FLORES за
    `verdict_rule_notes@54e536c`, успадкування A3.2), `gguf_identity` (sha256 і тензорний підпис = FLORES),
    `f16_identity` on=off 8/8 мов, `det` ratio 1.0/0.0, `logs` ok; `passed=true`, `problems=[]`.
  - **Покриття/вердикт:** 56 з 160 очікуваних рядків S1-V (2 з 6 моделей G; 35%).
    **S1-V вердикт не обчислювався** (неповні дані: немає 4 моделей/104 рядків; `s1v_2` ще QUEUED);
    вердикт за A4 рахує координатор після повного набору.
- **`s1v/table_e13_s1v.csv` (s1v_1+s1v_2, `agent2/2026-12-20-e13@94073e4`, 112 рядків) — накопичувальна перевірка без вердикту.**
  sha256 CSV `a80360e12d6f7a7dfc8c395ae73c46eb274b779530634d296e03ee08d145c6f3`; `s1v/gates_summary.json`
  (4 моделі, усі `passed=true`, `problems=[]`); нові V1-файли: `v1_llama-3.2-3b_ntrex.json` sha256 `3f52ae1b…`,
  `v1_gemma-3-4b-pt_ntrex.json` sha256 `e40f53d9…`. Звіт: `input_checks/table_e13_s1v_2_2026-12-22.json`.
  - **Формат/арифметика:** 112 рядків, 29 колонок (порядок ok), 0 дублікатів; 4 моделі × свої конфіги з
    замороженого `configs.json` (усі 4 набори точно збігаються): gemma-3-4b-pt 4 конфіги × 8 = 32;
    llama-3.2-3b 3 × 8 = 24; qwen2.5-1.5b 4 × 8 = 32; qwen3-1.7b-base 3 × 8 = 24; мови — всі 8 основних;
    `n_ctx` за S1-V meta; V1/V2-lite pass 112/112; pooled nll (медіана 2.24); 0 розбіжностей
    `rel`/`dnll_char`/CI/`R`; `bytes_per_token` = формула; 6/6 використаних пар `(K,V)` покриті `match=True`
    (нових kv-блоків не додано).
  - **Гейти:** for усіх 4 моделей V1 8/8 мов true, `v2lite=pass` (модельний статус FLORES за
    `verdict_rule_notes@54e536c`), `gguf_identity`/`f16_identity`/`det`/`logs` ok, `passed=true`, `problems=[]`.
  - **Покриття/вердикт:** 112 з 160 очікуваних рядків S1-V (4 з 6 моделей G; 70%); немає EuroLLM-1.7B і
    Llama-3.1-8B (їх 3 × 8 + 3 × 8 = 48 рядків, `s1v_3` launched). **S1-V вердикт не обчислювався** (неповні дані).
- **`s1v/table_e13_s1v.csv` (s1v_1+s1v_2+s1v_3, `agent2/2026-12-20-e13@87e78c6`, 160 рядків) — повна матриця S1-V.**
  sha256 CSV `093b6c2661254e82bc87633aaf95c5f30c5c863fce0334f86d880425db99ac26`; `s1v/gates_summary.json`
  sha256 `d3e4487a5e32d0c89147f94f42949675fa8749f2f65824bfc5363acd0eaa33ac`; нові V1-файли:
  `v1_eurollm-1.7b_ntrex.json` sha256 `b039bc7a…`, `v1_llama-3.1-8b_ntrex.json` sha256 `3f52ae1b…`
  (однаковий з llama-групою). Звіт: `input_checks/table_e13_s1v_3_2026-12-22.json`.
  - **Формат/арифметика:** 160 рядків, 29 колонок (порядок ok), 0 дублікатів; 6 моделей G, набори конфігів
    кожної моделі точно збігаються із замороженим `s1v/configs.json@54e536c` (3/4/3/3/4/3 = 20 конфігів × 8 мов = 160
    рядків); мови — всі 8 основних; `n_ctx` за S1-V meta (0 відхилених); V1/V2-lite pass 160/160; pooled nll
    (медіана 2.19); 0 розбіжностей `rel`/`dnll_char`/CI/`R`; `bytes_per_token` = формула; 6/6 пар `(K,V)`
    покриті `match=True` (нових kv-блоків не додано).
  - **Гейти:** для всіх 6 моделей V1 8/8 мов true, `v2lite=pass` (модельний статус FLORES за
    `verdict_rule_notes@54e536c`), `gguf_identity`/`f16_identity`/`det`/`logs` ok, `passed=true`, `problems=[]`.
  - **Покриття:** **160/160 рядків (6/6 моделей G)** — повна матриця S1-V; вердикт обчислено в §3.4b.
- **`table_e13_survey.csv` (s_enuk_1, `agent2/2026-12-20-e13@0f8b69e`, 1532 рядки) — без вердиктів.**
  sha256 CSV `1a5bdff7500dc0baf4ada4306da43c0f86526653b525bd8041d8e6c5f74b2110`; `gates_summary.json` sha256
  `91ca838e8e9a9cbdc19e934948feddf085ce98c103d3460984060798d24ef64a`; validation V2-lite qwen3-0.6b-base sha256
  `007b8120…`, llama-3.2-1b sha256 `300e4dc3…`. Звіт: `input_checks/table_e13_survey_s_enuk_1_2026-12-22.json`.
  - **Формат/арифметика/гейти:** 1532 рядки, 29 колонок (порядок ok), 0 дублікатів; 8 моделей (6 G по 248 рядків
    31 конфіг × 8 мов + `qwen3-0.6b-base` і `llama-3.2-1b` по 22 рядки: 11 конфігів сітки C × EN+UK); усі
    V1/V2-lite pass 1532/1532; pooled nll; 0 розбіжностей `rel`/`dnll_char`/CI/`R`; `bytes_per_token` = формула;
    16/16 пар `match=True`; A3 `n_ctx` 0 відхилених; validation для двох нових моделей status pass.
  - **kv_bytes:** наш `kv_bytes_check.csv` додав 52 блоки survey s_enuk_1 (нові моделі: Qwen3-0.6B 6/6 пар сітки C,
    Llama-3.2-1B 6/6) → **661 блок, усі match=True**.
  - **Покриття (без вердиктів):** G_main повний 6/6; S — **10 з 17** моделей, але дві нові S-моделі мають лише
    EN+UK (22 з 88 очікуваних клітинок C×основні кожна); повного S немає → **S3/S4 не обчислено** (`s_enuk_2/3`
    дадуть ще 4 S-додаткові моделі лише EN+UK; решта основних мов S — окремим блоком).
- **`table_e13_survey.csv` (s_enuk_2, `agent2/2026-12-20-e13@89f6425`, 1576 рядків) — без вердиктів.**
  sha256 CSV `bd9937a6177cdaa2a94436d1e850b1786c56d04ba384928d349291c2372f49e0`; `gates_summary.json` sha256
  `24264cd47eee6033681f334530e0c1e957373a5dd2119484005acf588ebc8d06`; validation V2-lite qwen3-4b-base sha256
  `344dca6c…`, smollm2-1.7b sha256 `bc0e4047…`. Звіт: `input_checks/table_e13_survey_s_enuk_2_2026-12-22.json`.
  - **Формат/аритметика/гейти:** 1576 рядків, 29 колонок (порядок ok), 0 дублікатів; 10 моделей (6 G по 248 +
    4 S-додаткові по 22 EN+UK: `qwen3-0.6b-base`, `llama-3.2-1b`, `qwen3-4b-base`, `smollm2-1.7b`); V1/V2-lite
    pass 1576/1576; pooled nll; 0 розбіжностей `rel`/`dnll_char`/CI/`R`; `bytes_per_token` = формула; 16/16 пар
    `match=True`; `n_ctx` 0 відхилених; validation нових моделей status pass.
  - **kv_bytes:** +52 нові блоки survey s_enuk_2 (Qwen3-4B-Base 6/6, SmolLM2-1.7B 6/6) → **713 блоків, усі match=True**.
  - **Покриття:** G_main 6/6; S — **12 з 17** моделей, але 4 нові S-моделі лише EN+UK (22/88 клітинок кожна);
    повного S немає → S3/S4 не обчислено.
- **`table_e13_survey.csv` (s_enuk_3 partial, `agent2/2026-12-20-e13@8a4b6b3`, 1598 рядків) — без вердиктів.**
  sha256 CSV `299f21845c76ef304c12d9e956d631831ea665bdfb3ef7b3c6cd8b5f4d10f7fa`; `gates_summary.json` sha256
  `c40b3a32bed60e2ca98ae164530d5e1ad31b8c27ef3528df0e6797f20da6c7ba`; validation V2-lite olmo-2-0425-1b sha256
  `9d2f3cda…`. Звіт: `input_checks/table_e13_survey_s_enuk_3_2026-12-22.json`.
  - **Формат/арифметика/гейти:** 1598 рядків, 29 колонок (порядок ok), 0 дублікатів; 11 моделей (6 G по 248 +
    5 S-додаткові по 22 EN+UK: додано `olmo-2-0425-1b`; `gemma-3-1b-pt` рядків немає — впав до даних, retry
    `s_enuk_3b`); V1/V2-lite pass 1598/1598; pooled nll; 0 розбіжностей `rel`/`dnll_char`/CI/`R`;
    `bytes_per_token` = формула; 16/16 пар `match=True`; `n_ctx` 0 відхилених; validation OLMo status pass.
  - **kv_bytes:** +26 нових блоків survey s_enuk_3 (OLMo-2-0425-1B 6/6 пар сітки C) → **739 блоків, усі match=True**.
  - **Покриття:** G_main 6/6; S — **13 з 17** моделей, але 5 нових S-моделей лише EN+UK (22/88 клітинок кожна);
    повного S немає → S3/S4 не обчислено; чекаємо `s_enuk_3b` (gemma-3-1b) і решту.
- **`table_e13_survey.csv` (s_enuk_3b, `agent2/2026-12-20-e13@960d46e`, 1620 рядків) — без вердиктів.**
  sha256 CSV `08b6374285089bca0c206de40dd493f1b9c68ee40638d8cea6ff7eabd2ff93f4`; `gates_summary.json` sha256
  `13f4e49b8ec211336a7e16437f8c3c44eae3ef1514f63bfd61dce5f15fa0f7c1`; validation V2-lite gemma-3-1b-pt sha256
  `e88af2c4…`. Звіт: `input_checks/table_e13_survey_s_enuk_3b_2026-12-22.json`.
  - **Формат/арифметика/гейти:** 1620 рядків, 29 колонок (порядок ok), 0 дублікатів; 12 моделей (6 G по 248 +
    6 S-додаткові по 22 EN+UK: додано `gemma-3-1b-pt` — **S EN+UK 6/6**); V1/V2-lite pass 1620/1620; pooled nll;
    0 розбіжностей `rel`/`dnll_char`/CI/`R`; `bytes_per_token` = формула; 16/16 пар `match=True`; `n_ctx` 0
    відхилених; validation gemma-3-1b-pt status pass.
  - **kv_bytes:** +26 нових блоків survey s_enuk_3b (Gemma-3-1B 6/6 пар сітки C) → **765 блоків, усі match=True**.
  - **Покриття:** G_main 6/6; S — **14 з 17** моделей, але 6 S-додаткових лише EN+UK (22/88 клітинок кожна);
    немає набору L (3 моделі) і решти основних мов S → повного S немає → S3/S4 не обчислено.

## 3.4a S1 і S2 на повному наборі G (22.12.2026; перші вердикти E13)

- **Вхід:** `table_e13_survey.csv` з `origin/agent2/2026-12-20-e13@4e4a9f54d8cfcb95b1695370e032c3846e46eb8f`
  (1488 рядків, 6 моделей G_main × 31 конфігурація сітки G × 8 основних мов; sha256
  `0b6f32e4b34fc6b5e8a0e6b9df9c0d7268539c6c6a378ef9ccf18f148715df14`), ваги Q8_0, гейти V1/V2-lite pass,
  `nll` — пулові суми (A3.3), `n_ctx` за A1; перевірка kv-bytes пар 16/16 `match=True`. План
  `results/2026-12-20_e13/PLAN.md` коміт `8842de2`, sha256 `3f8aea8b…`. Викликано `evaluate_s1` і `evaluate_s2`
  з `analyze_e13.py` (без S3/S4; повний `verdict_e13.json` не створювався, бо S 8/17 і S3/S4 чекають повного S).
  Вихід: `results/2026-12-20_e13/analysis/s1_s2_result.json`, `s1_cells_set_G.csv`, `s2_pairs.csv`.
- **S1 (Q1, повне покриття 126/126 клітинок = 6 моделей × 7 мов ≠ EN × X=0.5/1/2): вердикт «невизначено».**
  Порушень **4** (3.17% клітинок); це не «спростовано» (для нього потрібно 0 порушень), але й не
  «підтверджено»: за §8 дві моделі з **різних родин** (Qwen2.5 і Qwen3 — одна родина Qwen) не набираються.

  | модель | мова | X, % | c_EN | c_L | rel_L(c_EN), нижня межа 95% CI |
  |---|---|---:|---|---|---:|
  | qwen2.5-1.5b | ell | 0.5 | q8_0/q4_0 on, 11648 B | f16/q5_1 on, 19712 B | 0.633 |
  | qwen3-1.7b-base | bul | 1.0 | q5_1/q4_0 on, 37632 B | q8_0/q4_0 on, 46592 B | 1.424 |
  | qwen3-1.7b-base | ell | 1.0 | q5_1/q4_0 on, 37632 B | q8_0/q4_0 on, 46592 B | 2.411 |
  | qwen3-1.7b-base | ell | 2.0 | q5_1/q4_0 on, 37632 B | q8_0/q4_0 on, 46592 B | 2.411 |

  За X: 0.5 — 1 клітинка (qwen2.5-1.5b); 1.0 — 2 (обидві qwen3-1.7b-base); 2.0 — 1 (qwen3-1.7b-base); усі
  чотири — родина Qwen. Описово: `bytes(c_L)/bytes(c_EN)` медіана 1.0, мін 1.0, макс 1.692 (та сама
  qwen2.5-1.5b|ell X=0.5); обертання відрізняється лише в 1/126 клітинок (gemma-3-4b-pt|ell X=0.5:
  `c_L = q5_1/q4_0 off`), відкатів (fallback) 0. Жодних формулювань «майже підтверджено» чи «спростовано
  по суті»: вердикт за буквою плану — «невизначено».
- **Наслідок для A4/S1-V:** усі 4 клітинки FLORES-порушень в одній родині Qwen; за A4 «відтворено» вимагає
  щонайменше двох родин моделей, тому на NTREX цей вердикт **недосяжний** — можливі лише «не відтворено»
  або «невизначено» (якщо NTREX-рядки з'являться).
- **S2 (Q2, на тих самих даних G): вердикт «Стабільний».** З 42 пар (модель × 7 мов ≠ EN) 21 має ≥ 3
  «шкідливі» конфігурації (`rel_EN_lo > 0.5 %`) і входить у вердикт: **15 stable** (≤0.25), **5 middle**,
  **1 unstable** (>0.5) — `qwen2.5-1.5b|ell` (MAE_rel 0.5082, m_L 2.1496); частка stable 15/21 = **0.7143**
  (≥ 2/3). **Вердикт спирається на 3 з 6 моделей G** (`eurollm-1.7b`, `qwen2.5-1.5b`, `qwen3-1.7b-base`, по 7
  пар); `gemma-3-4b-pt`, `llama-3.1-8b` (0 шкідливих конфігурацій) і `llama-3.2-3b` (2) виключаються як
  insufficient за правилом ≥3 — читач не має припускати, що всі 6 моделей перевірено на стабільність.
  Описово: у всіх 14/14 пар, де є обидва rot-режими, `m_L(on) ≠ m_L(off)`.
- **Розвідувальна чутливість S2 (не зареєстрований вердикт; чітко марковано):** якщо додати рядки T54
  `e13_rows.csv` (`claude/2026-12-19-ggmlbridge@1eae5f0`, sha256 `a1b30760…`; qwen2.5-0.5b і qwen2.5-3b, сітка C
  main), то 35 дійсних пар: 21 stable, 12 middle, 2 unstable, частка stable 0.60 (<2/3), unstable 5.7%
  (<1/2) → вердикт «невизначено»; `s1_s2_result.json` → `S2_sensitivity_exploratory_G_plus_T54` і
  `s2_sensitivity_G_plus_T54_pairs.csv`. Це не заміна S2: зареєстроване до даних тлумачення (запис у §4
  від 21.12: «коли набір G повний: S1 і S2; коли повний S: S3 і S4») відносить S2 до набору G; суміш
  додає неповний S (8/17, популяція залежить від часу) і інший виконавець/сітку C. Якщо координатор захоче
  зробити S-інклюзивний S2 основним — це окрема явна поправка (у стилі A5), не тиха заміна.
- **S1-V список конфігів (A4) зафіксовано до запуску NTREX:** `results/2026-12-20_e13/s1v/configs.json`
  (вихід `--print-s1v-configs`, 77 КБ): на модель f16/f16 + усі різні c_EN/c_L з FLORES G при X=0.5/1/2;
  кількість конфігів 4/3/3/4/3/3: qwen2.5-1.5b — `q8_0/q4_0 on`, `q8_0/q5_1 on`, `f16/q5_1 on`, f16/f16;
  qwen3-1.7b-base — `q5_1/q4_0 on`, `q8_0/q4_0 on`, f16/f16; llama-3.2-3b — `q4_0/q4_0 on`, `q5_1/q4_0 on`,
  f16/f16; gemma-3-4b-pt — `q4_0/q4_0 on`, `q5_1/q4_0 off`, `q5_1/q4_0 on`, f16/f16; eurollm-1.7b —
  `q4_0/q4_0 on`, `q5_1/q4_0 on`, f16/f16; llama-3.1-8b — `q4_0/q4_0 on`, `q5_1/q4_0 on`, f16/f16.
  `n_violation_cells=4`, `flores_s1_verdict=невизначено`; у файлі записані матричне правило (кожен конфіг
  моделі на всі 8 основних мов) і примітки A4.
- **S3/S4 не обчислювалися** (потрібен повний набір S; зараз 8/17 на C_main); S1-V обчислено пізніше на повних
  160/160 рядках (§3.4b; вердикт «невизначено»).

## 3.4b S1-V на NTREX (A4; повний 6/6 G, 160/160 рядків; 22.12.2026)

- **Вхід:** FLORES `table_e13_survey.csv`@`87e78c6` (sha256 `0b6f32e4…`, незмінний від `4e4a9f5`; 6 моделей G
  проходять V1/V2-lite і A1 n_ctx, 16/16 пар kv-bytes) + NTREX `s1v/table_e13_s1v.csv`@`87e78c6`
  (sha256 `093b6c26…`; 160 рядків, 6 моделей G, конфіги = заморожений список `s1v/configs.json@54e536c`,
  перевірений ДО NTREX; 6/6 пар kv-bytes, A1/S1-V n_ctx 0 відхилених). Викликано `evaluate_s1v` за A4
  (models = set G, 8 основних мов, X = 0.5/1/2 %); вихід:
  `results/2026-12-20_e13/analysis/s1v_result.json`, `s1v_cells.csv`.
- **Вердикт S1-V: «невизначено».** FLORES-порушень 4 клітинки (з §3.4a); на NTREX усі **4/4 відтворено**
  (`ntrex_rel_L(c_EN)_lo > X`, `ntrex_en_complete=true`), але `families_with_reproduction = ["qwen"]` — лише одна
  родина (Qwen2.5 і Qwen3 разом за §8). За A4 «відтворено» вимагає ≥ половини клітинок **і ≥ 2 родин**
  моделей, «не відтворено» — жодної відтвореної; тому формально «невизначено» (ntrex_en_complete=true — жодної
  відсутньої клітинки у знаменнику). Цепочка передбачення записана **до** NTREX-даних: (а)
  `s1v/configs.json@54e536c` `verdict_rule_notes` («single-family → reproduced unreachable») і (б) §3.4a
  «Наслідок для A4/S1-V» (той самий коміт, до запуску s1v_1). Тепер вона збулася буквально: та сама
  одно-родинна структура, що дала «невизначено» в S1 на FLORES, відтворилася на NTREX.

  | модель | L | X, % | c_EN | c_L | FLORES rel_L_lo | NTREX rel_L_lo | NTREX reproduction | NTREX rel_hi(c_L) ≤ X |
  |---|---|---:|---|---|---:|---:|---|---:|
  | qwen2.5-1.5b | ell | 0.5 | q8_0/q4_0 on | f16/q5_1 on | 0.633 | 0.711 | так | 0.224 ≤ 0.5 |
  | qwen3-1.7b-base | bul | 1.0 | q5_1/q4_0 on | q8_0/q4_0 on | 1.424 | 1.072 | так | 0.226 ≤ 1.0 |
  | qwen3-1.7b-base | ell | 1.0 | q5_1/q4_0 on | q8_0/q4_0 on | 2.411 | 2.055 | так | 0.269 ≤ 1.0 |
  | qwen3-1.7b-base | ell | 2.0 | q5_1/q4_0 on | q8_0/q4_0 on | 2.411 | 2.055 | так | 0.269 ≤ 2.0 |

- **Описово (зареєстрований описовий статистик A4, окремо від вердикту):** у всіх 4 клітинках, де `c_EN`
  порушував бюджет якості мови, вибір конфіга за самою мовою (`c_L`) тримає бюджет і на NTREX:
  `ntrex_rel_L(c_L)_hi ≤ X` у **4/4** клітинках, `share_of_violation_cells = 1.0`. Це факт лише про ці 4
  порушні клітинки, не про всі 126 і не вердикт.
- **Повнота:** S1-V обчислено на **повному зареєстрованому вході** (6/6 G, 160/160 рядків) — це **остаточний
  S1-V** за чинним планом (розширення можливе лише поправкою), без проміжного ярлика.
- **S3/S4 не обчислювалися** (потрібен повний набір S; зараз 8/17); повний `verdict_e13.json` не створювався;
  S1/S2 у `analysis/s1_s2_result.json` без змін.

## 3.5 Розвідувальний аналіз UK/EN на `q4_0/q4_0`: `ratio_4bit/`

- Окреме завдання координатора (не вердикт E13 і не заміна S2/Q2): `scripts/e13_ratio_4bit.py` перераховує з raw score-файлів (396 файлів, sha256 у `ratio_4bit/used_score_files.csv`) відношення втрат UK/EN для старих моделей поза Qwen2.5/Spectra (15 on, 11 off), configs `q4_0/q4_0`, `f16/q4_0`, `q4_0/f16`, метрик `rel_pct`, `dnll_char`, `dnll_window`, з бутстрепом по моделях і родинах, LOO/LOF, медіаною й критерієм знаків; E13-пул (2 моделі) окремо; flores11 інші мови окремо. Повний звіт: `results/2026-12-20_e13/ratio_4bit/REPORT.md`, дані: `summary.json`, `summary.csv`, `leave_one_*_out.csv`, `model_language_metrics.csv`, `used_score_files.csv`.
- Числа обчислено **після** реєстрації правил bits (`ef2fc59a`, 22.12 01:45) і **до** будь-яких даних bits; статус — розвідувальний. Головне: на `q4_0/q4_0` середнє UK/EN ~2 (off 1.99; 10 моделей без `qwen3-8b-base-nobos` 2.13 — точно як у координатора; on 15 моделей 2.65), але медіана моделей ~1.42, а on-«вдвічі» значною мірою дає Qwen3-8B (без родини Qwen3 сімейно-збалансоване 1.52); on 14 моделей координатора (0.328/0.170) не відтворюється жодним 14-варіантом; на flores11 інші мови ×2 не показують. `denCI` знаменника чіпає нуль для `f16/q4_0`/`q4_0/f16` on — там відношення не інтерпретуються.

## 3.6 Незалежна перевірка досліду bits: `bits_check/`

- `scripts/e13_bits_check.py` — власний аналізатор delta за `origin/claude/2026-12-22-bits:results/2026-12-22_bits/PLAN.md` (коміт `ef2fc59a`, sha256 `aca768c1…`), без читання коду bits. Реалізовано: `(log2 L, ln KL)`, лінійна інтерполяція, ціль `KL_EN(L_t)` (L_t=4/8/16), останній перетин згори донизу, крайня екстраполяція з позначкою, >1 біт за сітку → NaN, `delta = b_мова − b_EN`; помічники B1/B2/B3 за буквою плану.
- Синтетика: `bits_check/synthetic_test.json` — 12 тестів кривих пройдено в межах 0.03 біта (степенева `L^-2` — точно; сіткова `(L−1)^-2`, зсув 0.5: похибка 0.0003/0.0009/0.0018 для target 16/8/4; екстраполяція 1 біт — точно 5.0; 2 біти — NaN), 7 перевірок B1/B2/B3 пройдено.
- **Дані bits (interim: 6 моделей / 6 родин на обох корпусах; обертання 0–2 для всіх 6 моделей на обох корпусах; 48 вікон для gemma/llama)** з'явилися: `origin/claude/2026-12-22-bits@809e7a5463147c1cbd181bdd69bbdcc5324678a5` (16:41:42; NTREX bul/tur/ell додано — пул 70 клітинок, 428 delta-точок; B1 UK/B2 UK/B3/контраст/metric без змін; `ee05b09` — Qwen2.5-0.5B + 6 мов FLORES `pool=0`; `6229881` — EuroLLM-1.7B завершено; `accca7d` — Qwen2.5-1.5B `pool=0`; `ca2e232` — OLMo-2-1B rot1–2 NTREX; `7a3c7ed` docs: німецька на NTREX на межі зерна; `3730e93` — OLMo NTREX; `bbd9499` gpu3 додав FLORES pol/ces/bul/tur/ell для 5 моделей і NTREX pol/ces; `1218639` додав Qwen2.5-0.5B `pool=0` поза пулом; `b5b844a` support D-A3/D6, `b412dc7` support Granite/Phi/Salamandra/Llama-3.2-1B — інший трек; NTREX bul/tur/ell прийшли support-комітами `d7ae373`/`809e7a5` 16:41, окремого журналу bits про це немає; PLAN sha той самий `e0c316c3` від ee05b09) — `data/` для eurollm-1.7b (тепер повністю: 3 обертання, усі мови — gpu4), gemma-3-4b-pt, llama-3.2-3b, olmo-2-1b (fp32, FLORES 8 мов + NTREX ukr/deu/pol/ces; обертання 1–2 на FLORES і NTREX), qwen3-1.7b, smollm3-3b; гейти pass; OLMo у пулі, `noise256` лише для eng — за планом для EN OLMo не використовується лише рівень L=256 (їхнє застереження G5: допуск EN ≥ сам ефект, свідчення EN слабке; сильніше UK). OLMo NTREX: EN/UK CPU, DE/PL/CS GPU (fp32), помітно для межової клітинки deu. Незалежний аналізатор (код bits не читався) читає лише `windows.csv`/`meta.json`, усереднює суми KL по обертаннях за B-A1/B-A2 (EN/UK, L=8,11,16,23,32), лишає обертання 0 для L=4/B3 та інших мов, спільна сітка EN/мова для NTREX (B-A2 p2); синтетика 12+7 тестів пройдено. Результати → `bits_check/b1_b3_results.json`, деталі в `bits_check/REPORT.md`:
  - **B1 (UK, L16):** FLORES 6 моделей — a +0.2161 [+0.0862, +0.3578], t [+0.0295, +0.4027] → підтверджено/t; b +0.2055 [+0.0734, +0.3391], t [+0.0291, +0.3819] → підтверджено/t; без Qwen3 (a +0.2137, b +0.2036) і LOO — підтверджено; частка >0 0.833 (5/6). **NTREX (6 моделей, 6 родин):** a +0.1949 [+0.0380,+0.3633], t [−0.0204,+0.4102] → підтверджено, але «не витримує t-інтервалу»; b +0.2452 [+0.0904,+0.4135], t [+0.0322,+0.4582] → підтверджено/t; без Qwen3 обидва підтверджені (a +0.1877, b +0.2377), LOO — усі підтверджені; DE: NTREX b +0.1057 [+0.0173,+0.2043] підтверджено, NTREX a — межа нуля (наш CI [−0.0030,+0.1843] невизначено, їхній [+0.0012,+0.1834] підтверджено; 20-зернову перевірку зробила сесія paper (третя незалежна реалізація): lo −0.0039…+0.0014, >0 у 4/20, українська стійка 20/20; їхній журнал 7a3c7ed чесно каже, що сам по зернах не перераховував; правило/зерно 0 не змінені — «межа, залежить від зерна», не «підтверджено»). Вердикти **проміжні** (по 6 моделей на корпус; остаточний ≥9), без B5.
  - **B2 (UK):** усі 4 клітинки підтверджено: NTREX a −0.0452 [−0.1012,−0.0001], NTREX b −0.0626 [−0.1424,−0.0064], FLORES a −0.0396 [−0.0891,+0.0030] (L4−L16 −0.0708 [−0.1669,+0.0204]), FLORES b −0.0339 [−0.0982,+0.0175] (L4−L16 −0.0674 [−0.1595,+0.0202]); relative −16.5…−25.5 %; примітка допуску у них 4/4, у нас 4/4; примітка «допуск більший за сам ефект» презентаційна й нестабільна між зрізами (4/4 → 3/4 → 4/4; не частина правила B2); звіряємо ядро — 4/4 у всіх зрізах, цього разу тексти теж 4/4, від примітки вердикт не залежить.
  - **B3 (6 моделей, OLMo входить):** rot0 з обох боків (B-A2 п. 6), L* (17,16,19,18,19,23); OLMo a 1.2468→0.9764, b 1.4257→1.1595; після поправки 6/6 у [0.8,1.25] обидва variant, `inside_before` 3 (a)/2 (b), `nontrivial` 3/3 (a) і 4/4 (b), середнє |ln| a 0.3297→0.0535, b 0.4008→0.0595 → «підтверджено». OLMo `lstar.json` тепер має `ukr` 0.1843779/L18 (збігається).
  - **metric_32_vs_48 (лише KL-частина, незалежно):** точки точні до 8.9e-16, CI ≤0.0026; D u16 gemma +0.02165/llama +0.07380, q4_0 gemma −0.08455/llama +0.05256; `rel_*`/ΔNLL-частина не перевірялася (немає у `windows.csv`); 3 з 3 названих Kaggle-моделей тепер з 48 вікнами, KL-агрегат B-A2 п. 7 узгоджений 3/3 наявних (їхній журнал: ΔNLL залежить від складу вікон, KL — ні; набір може поповнитись Colab-моделями); ΔNLL не перевірено.
  - **gpu3/OLMo NTREX `809e7a5` (інші мови + OLMo NTREX, NTREX bul/tur/ell; 428 delta-точок у пулі (всі 7 не-EN мов); 56 Qwen2.5-0.5b+1.5b поза пулом (B-A2 п. 10, розвідувальна таблиця їхня) пропущено; `2eae856` support Teuken-7B поза пулом):** FLORES pol +0.2100, ces +0.2136, bul +0.1989, tur +0.2718 підтверджено, ell +0.0596 невизначено (6 моделей); NTREX pol +0.2326 [+0.0925,+0.3820], ces +0.2805 [+0.1204,+0.4734], bul +0.1997 [+0.0388,+0.3594], tur +0.2644 [+0.1123,+0.4379] (6 моделей, підтверджено, t містить 0), ell +0.0476 [−0.1035,+0.2101] (5 моделей — без gemma-3-4b-pt: грецькі вікна не вмістились у T4, чекає sup8; невизначено). 70 клітинок пулу: **69/70** вердиктів (межа `ntrex|a|deu|L16`: точка 0.0875 в обох, наш CI [−0.0030,+0.1843] невизначено, їхній [+0.0012,+0.1834] підтверджено; клітинка зсунулась до порогу додаванням OLMo, різниця лише в RNG біля нуля; їхній журнал 7a3c7ed: 20 зерен дають lo −0.0039…+0.0014, >0 у 4/20 — «межа, залежить від зерна»), точки ≤5.0e-5.
  - **Контраст B-A2 п. 4 (UK − сер.(DE,PL,CS), rot0 для всіх чотирьох; n=6/6):** FLORES a +0.05284 CI [−0.01888,+0.12763], t [−0.0456,+0.1513]; b +0.04370 [−0.02734,+0.11127]; NTREX a −0.01075 [−0.08216,+0.06271], t [−0.10585,+0.08435], b +0.00388 [−0.08188,+0.08714], t [−0.10529,+0.11305]; n=6/6; нижня межа ≤0 в усіх 4 → `may_say_ukrainian_needs_more_bits=false` (збігається з їхнім; точки до 9e-17, CI ≤0.00289). **Головний результат проти українсько-специфічної редакції тези:** українська не вирізняється проти середнього DE/PL/CS, польська й чеська доплачують стільки ж; їхнє переформулювання — лишається ширше «неанглійським (слов'янським) мовам». EuroLLM тепер у контрасті; rot0 для всіх чотирьох — вимога B-A2 п. 4 виконана.
  - **Звірка:** 428 delta-точок max |Δ| 4.98e-5; B1 пул 70 клітинок, вердикти 69/70, точки ≤4.9e-5 (CI ≤0.0065, RNG); B2 UK core-вердикти 4/4 і примітка 4/4, точки до 2.2e-16, CI ≤0.0024 (L4−L16 FLORES: точки до 8.3e-17, CI ≤0.0023); B3 6 моделей, точки до 4.4e-16, CI ≤0.0206; metric KL 3 моделі, точки збігаються. **Розвідувальне `ee05b09` (Qwen2.5-0.5B поза пулом, 8 мов FLORES, B-A2 п. 10):** англійська втрачає найменше проти кожної з семи мов у кожній схемі, українська не найгірша; при L=16 модель зруйновано, delta не тлумачиться (їхній журнал 15:16). **lstar:** 24 записи, усі L збігаються, 21 delta збігаються (включно з OLMo ukr 0.1843779/L18 і EuroLLM-записами); 3 записи OLMo (`deu/pol/ces`) станом на `809e7a5` розходяться з їхнім же `delta.csv` (Δ +0.00214/−0.00096/−0.00095, L ті самі 17/18/18; базис однаковий rot0, наш перерахунок відтворює delta.csv) — їхня неузгодженість output-файлів; `ukr`-запис коректний (0.1843779/L18), анти-пікінг B3 для OLMo виконано. За їхнім маркером **Kaggle-половина пулу завершена; остаточний B1 (≥9 моделей) можливий лише з даними Colab** — обидва корпуси лишаються interim (6 моделей).

## 4. Що чекає даних

1. Реальні E13 rel-рядки (CSV розділу 6 + `n_ctx`) з усіх наборів (G/S/L) і гілок; уже перевірено
   survey 1620 рядків (6 моделей G_main: `qwen2.5-1.5b`, `qwen3-1.7b-base`, `llama-3.2-3b`, `gemma-3-4b-pt`,
   `eurollm-1.7b`, `llama-3.1-8b` + 6 S-додаткові `qwen3-0.6b-base`, `llama-3.2-1b`, `qwen3-4b-base`, `smollm2-1.7b`,
   `olmo-2-0425-1b`, `gemma-3-1b-pt` лише EN+UK) і T54 176 рядків (`qwen2.5-0.5b`, `qwen2.5-3b` по 88). **G на основних
   мовах повний (6/6), S — 14/17 моделей, але 6 нових неповні (лише EN+UK)**; S1/S2/S1-V уже обчислені (§3.4a/3.4b); S3/S4 — коли буде повний S;
   `verdict_e13.json` для S3/S4 на неповних даних не створювався.
2. ~~8 пар (K,V) сітки G~~ — закрито: `kv_bytes_check.csv` оновлено 99 m1 + 164 m2 + 66 m3 + 100 m4 + 52 s_enuk_1 +
   52 s_enuk_2 + 26 s_enuk_3 + 26 s_enuk_3b (765 блоків, усі match=True, 16/16 пар сітки G), `analyze_e13.py` більше не блокується цими парами.
3. Гейти V1/V2-lite (з A3.2 — `pass_inherited`) на реальних парах (для Qwen
   `arb_Arab`/`hin_Deva` звернути увагу на Unicode-нормалізацію HF decode; V1 — окремий крок
   на скорері). Для кожного CSV: формат розділу 6 + `n_ctx`, одиниці `nll` (A3.3 — пулові
   суми), гейти, kv-bytes, покриття моделей/мов (без вердиктів на неповних даних).
4. ~~Коли набір G на основних мовах повний: S1 і S2; `--print-s1v-configs` з CSV FLORES — окремим комітом до запуску NTREX.~~
   Зроблено (22.12 06:47, §3.4a): G_main 6/6, S1 «невизначено» (4 порушення, всі Qwen), S2 «Стабільний»
   (21 пара, 15 stable; чутливість G+T54 розвідувально → «невизначено»), `s1v/configs.json` зафіксовано.
5. ~~S1-V — після повних NTREX-рядків (`--ntrex-csv`) і вже зафіксованого списку конфігів; «відтворено» за A4
   недосяжне (порушення лише Qwen).~~ Зроблено (22.12 10:16, §3.4b): повні 160/160, 6/6 G; вердикт «невизначено»
   (4/4 відтворено, але одна родина Qwen), описово c_L≤X 4/4. Лишається S3/S4 (зараз S 10/17, дві нові лише EN+UK → не обчислено).

## 5. Відкриті питання / пропозиції (стан на 22.12 16:55)

1. **A2 (S3)** — затверджена координатором 21.12 і внесена в `PLAN.md` комітом `8842de2`
   (див. 1a); питання закрите.
2. **E13L-A3 (Colab)**: A3.3 у `PLAN.md` тепер фіксує пулові суми `nll_base`/`nll` для CSV,
   Colab приводить свій CSV до цієї конвенції. Чи перегенеровано його `table_e13_large.csv`
   (пулові суми + `n_ctx` + `pass_inherited`) — перевірити, коли з'явиться.
3. **`n_ctx` у T54 B-A6 / A1:** A3.1 задає правило прийняття: рядок приймається, якщо `n_ctx`
   виклику ≥ A1 для пари (модель, мова); перевірка f16/f16 EN на двох n_ctx; при провалі
   перерахунок за A1. `analyze_e13.py`/`kvselect` це реалізують; на всіх перевірених CSV (T54 0.5b/3b,
   survey 744/992/1488 рядків) 0 відхилених рядків (n_ctx ≥ A1; у survey — точно A1), а f16/f16 EN
   на двох n_ctx — відношення 1.0 у `gates_*.json`/`kernel_meta_m1.json` (A3.1 two-n_ctx підтверджено).
   A3.1 читаємо як перевірку на пристрій (T4 покрито m1); якщо координатор захоче перевірку на кожну
   модель, дешево додати `nctx_check` у m3/m4.
4. **Colab `v2lite` = `inherited: ...`** — A3.2 визначає успадкування як точне `pass_inherited`
   за умови збігу підпису GGUF і f16/f16 EN+UK; рядок `inherited: ...` без цих доказів
   гейт не проходить.
5. **Назва survey-гілки:** дані survey-сесії — у `agent2/2026-12-20-e13` (на `origin` з 21.12;
   на 22.12 16:53 `960d46e`); `table_e13_survey.csv` m1–m4 + s_enuk_1/2/3/3b (1620 рядків, 12 моделей) уже є й перевірений
   (3.4): G_main повний 6/6, S 14/17 (6 нових лише EN+UK; S EN+UK 6/6); S1-V повні 160/160 рядків (6/6 G), вердикт у §3.4b.
6. **S2 і T54 (чутливість):** зареєстроване тлумачення (§4, до даних) — S2 на G; додавання T54 рядків
   (qwen2.5-0.5b/3b, сітка C) змінює розвідувальну чутливість на «невизначено» (35 пар, stable 0.60);
   якщо координатор захоче зробити S-інклюзивний S2 основним — потрібна явна поправка A5, і це має сенс
   лише після повного S. S1-V за A4: «відтворено» недосяжне (усі 4 FLORES-порушення в родині Qwen).

## 6. Коміти цієї сесії (усі без AI-атрибуції)

- `5763b847d2aeb3d90033a8feb567ebaeaec4ead2` — A1 у `PLAN.md` (перший коміт, push).
- `d153fadba870b996e3ff08e11126c1ef699c4ef1` — ids за A1 (128 файлів + `ids_meta.json`), `e13_make_ids.py`, `e13_registry.py`.
- `e3c53261788eae934af0c915d42775c860cd5c8b` — `covariates.csv` (джерела/`config.json`), `kv_bytes_per_model.csv`, `kv_bytes_check.csv`, скрипти `e13_covariates.py`, `e13_fetch_configs.py`, `e13_kv_bytes.py`.
- `92be816bc4e9e2af4fd752468725c70478b91494` — `tools/kvselect/` і `tests/test_kvselect.py`.
- `4b9498554c756762a390f955e82f649247500370` — `scripts/analyze_e13.py` і `tests/test_analyze_e13.py`.
- `8842de22abc7d238a9a4a1ffe8a433332d63bd1e` — поправки A2, A3, A4 у `PLAN.md` дослівно (21.12, push до даних).
- `c08bac9896044ebba5c3f543d7d0c679fe2fa423` — S1-V ids за A4: 40 ids-файлів + `s1v/meta.json` + `scripts/e13_make_s1v_ids.py`.
- `d05a7102380940cfefc2bf83c8a800d46fcfb6dc` — `analyze_e13.py`/`kvselect`: `pass_inherited`, правило `n_ctx` A3 (окрема `s1v/meta.json`), S1-V A4, `--print-s1v-configs`; тести 43 passed.
- `15b28542a6a1bf68ba24f28875f8485af12d2946` — оновлення `E13_REPORT.md` після A2–A4, S1-V ids, аналізатора і стану гілок.
- `3fd6fae66f1af34a5398fa5a3b2533e2164ba8cd` — `scripts/e13_check_input.py`, `input_checks/qwen2.5-3b_2026-12-21.json`, перевірка першого E13 CSV і оновлення звіту (без вердиктів).
- `721fce9bcce4a7160729295cf10f63ebefa3f3c3` — `input_checks/qwen2.5-0.5b_2026-12-21.json`, `input_checks/e13_rows_combined_2026-12-21.json`, оновлення `E13_REPORT.md` (другий CSV і зведений 176 рядків; покриття 2/17 S, G немає; без вердиктів).
- `df105faa985a1e3d5e3f2b95ac301b04476f35e0` — оновлення `E13_REPORT.md`: стан survey-гілки `agent2/2026-12-20-e13` (S-A1, HF-еталони, m1 Qwen2.5-1.5B запущено; CSV ще немає).
- `48f93389137e731441e9afd99b571cc0b341207a` — `table_e13_survey_m1_2026-12-22.json`, `scripts/e13_check_input.py` (гейт-підсумки survey + validation JSON), `kv_bytes_check.csv` (+99 блоків survey m1, 16/16 пар), оновлення `E13_REPORT.md` (перевірка survey m1, покриття G 1/6, S 3/17; без вердиктів).
- `19ee5b5f2484ee6fbb9e1884c73e99626e6e0015` — `table_e13_survey_m2_2026-12-22.json`, `kv_bytes_check.csv` (+164 блоки survey m2, 443 блоки, 16/16 пар), оновлення `E13_REPORT.md` (перевірка survey m2 744 рядки, покриття G 3/6 і S 5/17; без вердиктів).
- `67edc07bdd225a10e1d4c29fb4d5303ed1b108bb` — `scripts/e13_ratio_4bit.py`, `results/2026-12-20_e13/ratio_4bit/` (розвідувальний UK/EN ratio 4-bit зі score-файлів; без вердиктів).
- `c1eaa4960665b9bf8fac78bee8bbe34a8dc27bed` — `scripts/e13_bits_check.py`, `results/2026-12-20_e13/bits_check/` (незалежний delta-аналізатор за PLAN bits, синтетичні тести 12 кривих + 7 порогів B1–B3 + L*; даних bits ще немає), оновлення `E13_REPORT.md`.
- `c96c069b3151466dc068042133625f6e012425ee` — примітка в `bits_check/REPORT.md` про поправку плану bits (бюджет) і поточний sha256.
- `873103fd0cfed23ab5667acaa838f79f87ceaf4a` — примітка про B-A1 (гейти/повтори, можливе усереднення трьох кривих; правила й delta ті самі) у `bits_check/REPORT.md`.
- `61e88aa076f2d7abb3ac6f92010a524d21bab6a2` — `table_e13_survey_m3_2026-12-22.json`, `kv_bytes_check.csv` (+66 блоків survey m3, 509 блоків, 16/16 пар), оновлення `E13_REPORT.md` (перевірка survey m3 992 рядки, покриття G 4/6 і S 6/17; без вердиктів).
- `061e4fcebef1b4904cf69189ebdf9d6f4c854a4a` — примітки про B-A2 у `bits_check/REPORT.md` і `E13_REPORT.md` (гейти/повтори gate_g5).
- `7fce3e9` (і `df78f88`) — незалежний bits адаптер/результати B1–B3 interim; див. §3.6.
- `df78f88` — `scripts/e13_bits_check.py` адаптер даних bits (лише `data/` і output-файли, не код), `results/2026-12-20_e13/bits_check/b1_b3_results.json`, B1–B3 незалежно на interim 5 моделях і звірка з їхніми outputs; оновлення `bits_check/REPORT.md` і `E13_REPORT.md`; B1 «підтверджено» проміжний (t-інтервал містить 0), B2 підтверджено з приміткою допуску, B3 підтверджено.
- `7fce3e9` — пін хеша `df78f88` у списку комітів.
- `6a63818` — `input_checks/table_e13_survey_m4_2026-12-22.json`, `kv_bytes_check.csv` (+100 блоків survey m4 → 609 блоків, 16/16 пар), оновлення `E13_REPORT.md` (перевірка survey m4 1488 рядків, 6 моделей; G_main 6/6 повний, S 8/17; без вердиктів S1–S4/S1-V).
- `54e536c` — `analysis/{s1_s2_result.json,s1_cells_set_G.csv,s2_pairs.csv,s2_sensitivity_G_plus_T54_pairs.csv}`, `s1v/configs.json` (A4 list до NTREX), оновлення `E13_REPORT.md` §3.4a/4/5: перші вердикти E13 на повному G — S1 «невизначено» (4 порушення, усі Qwen), S2 «Стабільний» (21 пара, 15 stable; чутливість G+T54 розвідувально «невизначено»); S3/S4 не обчислено (S 8/17).
- `cb501d8` — оновлення `E13_REPORT.md` про survey `ed9d2ea` (S1-V jobs, заморожені configs/meta).
- `3912fed` — `scripts/e13_bits_check.py` адаптер обертань 1–2 і 48 вікон (лише дані/output bits, код не читався), `bits_check/b1_b3_results.json` (B1–B3 + KL-only metric_32_vs_48 на 5 моделях, interim), `bits_check/synthetic_test.json` (self-test pass), оновлення `bits_check/REPORT.md` і `E13_REPORT.md` §3.6: B1 NTREX +0.2087 [+0.0332,+0.3943], B2 підтверджено 4/4, B3 без змін; звірка 108 delta точок ≤4.97e-5, B1 19/20 (межа deu L8).
- `18acc97` — `scripts/e13_bits_check.py` (тихий stderr для відсутнього `lstar.json`; L4−L16 у звірці B2), `bits_check/b1_b3_results.json` (B1–B3 + KL-only metric_32_vs_48 на 6 моделях: OLMo-2-1B додано; FLORES B1 +0.2154, t>0; NTREX 5 моделей без змін), оновлення `bits_check/REPORT.md` і `E13_REPORT.md` §3.6; звірка 120 delta точок ≤4.97e-5, B1 20/20, B2 4/4 (L4 точки ≤6.9e-17), B3 без змін.
- `6b41c83` — оновлення `bits/b1_b3_results.json` до голови bits `1218639` (лише ref-хеш; B1–B3 ідентичні) і примітка в звітах, що Qwen2.5-0.5B додано поза пулом (`pool=0`) і в B1–B3 не входить.
- `00f8e51` — `bits_check/b1_b3_results.json` на bits `405c09a` (OLMo обертання 1–2 на FLORES): FLORES B1 a +0.2152 [+0.0849,+0.3579] t [+0.0280,+0.4024], b +0.2035 [+0.0705,+0.3385], t>0 обидва; B2 FLORES оновлено; NTREX/B3 без змін; звірка B1 20/20, B2 4/4, L4 CI ≤0.0023; оновлення `bits_check/REPORT.md` і `E13_REPORT.md` §3.6.
- `8b60bd2` — `input_checks/table_e13_s1v_1_2026-12-22.json` і оновлення `E13_REPORT.md`: перевірка часткового S1-V s1v_1 (56/160 рядків, 2/6 моделей, усі гейти pass, конфіги = заморожені; без вердикту); оновлено стан survey `e20bd2f` і s1v_2/3.
- `ab4f7c9` — `input_checks/table_e13_s1v_2_2026-12-22.json` (накопичувальні 112 рядків, 4/6 моделей, усі перевірки ok, конфіги = заморожені, без вердикту); оновлення `E13_REPORT.md` стану survey `94073e4` (s1v_2 COMPLETE, s1v_3 launched).
- `8e0bb9c` — `scripts/e13_bits_check.py` підтримка всіх мов пулу, спільна сітка EN/мова (B-A2 p2), контраст B-A2 п.4, lstar для всіх мов; `bits_check/b1_b3_results.json` на bits `bbd9499` (302 delta-точки, 58 B1-пул, контраст, lstar); оновлення `bits_check/REPORT.md` і `E13_REPORT.md` §3.6 (головний результат проти тези: контраст ≈0, may_say=false; знайдено розбіжність OLMo lstar vs delta.csv).
- `9474c05` — `input_checks/table_e13_s1v_3_2026-12-22.json`, `analysis/{s1v_result.json,s1v_cells.csv}`, оновлення `E13_REPORT.md` §3.4/3.4b/4/5: S1-V на повних NTREX 160/160 (6/6 G) — вердикт A4 «невизначено» (4/4 відтворено, але одна родина Qwen), описово c_L≤X 4/4; S3/S4 не обчислено (S 8/17).
- `eec4e65` — `scripts/e13_bits_check.py` (suffix B2 |point|<0.25 як у новому output; підтримка всіх мов/контраст/lstar з 8e0bb9c вже в коді), `bits_check/b1_b3_results.json` на bits `3730e93` (OLMo NTREX: B1 6/6, B2 6/6, B3 6/6, контраст 5/5; 318 delta, 22 lstar), оновлення `bits_check/REPORT.md` і `E13_REPORT.md` §3.6 (точки/вердикти; межа ntrex deu a16 57/58; OLMo lstar vs delta.csv).
- `9dfa38e` — оновлення `bits_check/b1_b3_results.json` на bits `ca2e232` (OLMo rot1–2 NTREX; B1 NTREX 0.1999/0.2503; B2 NTREX −0.0508/−0.0677; core B2 4/4, suffix presentation 3/4; 318 delta, contrast/B3/lstar unchanged), `scripts/e13_bits_check.py` (base verdict comparison), `bits_check/REPORT.md` і `E13_REPORT.md` §3.6 (німецька межа/20 зерен paper, презентаційний суфікс, ротаційний статус).
- `15520ea` — `input_checks/table_e13_survey_s_enuk_1_2026-12-22.json`, `kv_bytes_check.csv` (+52 блоки survey s_enuk_1 → 661 блок), оновлення `E13_REPORT.md` (перевірка 1532 рядки/8 моделей; G 6/6, S 10/17, нові лише EN+UK; без вердиктів S3/S4).
- `9e3e4b4` — `bits_check/b1_b3_results.json` на bits `6229881` (EuroLLM complete: 6 моделей 3-обертальні на обох корпусах; B1/B2/B3/контраст/metric оновлено; 360 delta, 24 lstar), оновлення `bits_check/REPORT.md` і `E13_REPORT.md` §3.6.
- `9c62ffd` — `input_checks/table_e13_survey_s_enuk_2_2026-12-22.json`, `kv_bytes_check.csv` (+52 блоки survey s_enuk_2 → 713 блоків), оновлення `E13_REPORT.md` (1576 рядків, 10 моделей; G 6/6, S 12/17, 4 нові лише EN+UK; без вердиктів S3/S4).
- `377ab9a` — `input_checks/table_e13_survey_s_enuk_3_2026-12-22.json`, `kv_bytes_check.csv` (+26 блоків survey s_enuk_3 → 739 блоків), оновлення `E13_REPORT.md` (1598 рядків, 11 моделей; G 6/6, S 13/17, 5 нових лише EN+UK; gemma-3-1b retry; без вердиктів S3/S4).
- `87f8977` — `bits_check/b1_b3_results.json` на bits `809e7a5` (NTREX bul/tur/ell: пул 70 клітинок, 428 delta-точок; UK/B2/B3/контраст/metric без змін; 69/70 пул), оновлення `bits_check/REPORT.md` і `E13_REPORT.md` §3.6.
- (цей коміт) — `input_checks/table_e13_survey_s_enuk_3b_2026-12-22.json`, `kv_bytes_check.csv` (+26 блоків survey s_enuk_3b → 765 блоків), оновлення `E13_REPORT.md` (1620 рядків, 12 моделей; G 6/6, S 14/17, 6 нових лише EN+UK, S EN+UK 6/6; без вердиктів S3/S4).
