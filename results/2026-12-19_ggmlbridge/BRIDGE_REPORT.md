# T54 — місток «симулятор ↔ llama.cpp» і розбір V2 Qwen2.5-7B (звіт; оновлюється після кожного блоку)

Гілка `claude/2026-12-19-ggmlbridge` (від вершини `claude/2026-12-19-realkv` = `1f62af8`), worktree `tenzo-kvlib`. Основне дерево, `master`,
`experimental`, `recovery`, `agent2/*`, гілки й Kaggle-ядра Colab- та survey-агентів не чіпано (survey-гілка читається лише через `git show`). GPU-годин у T54: **0**.

## Головне (для читача, що має хвилину)

1. **Знахідка, яка змінює читання T53.** Піновий llama.cpp (`7b923e6`) **за замовчуванням обертає K (і квантований V) перетворенням Адамара перед записом квантизованого кешу** (`src/llama-kv-cache.cpp:302-345`; вимикається `LLAMA_ATTN_ROT_DISABLE=1`). Опис «квантизація — лише округлення значень у кеші» (T53 і `PLAN.md` §1 цього мосту) неповний. Я знайшов це **після** провалу W1 (спроба 1) і зафіксував у поправці B-A3, яка прямо каже, що написана після провалу й після погляду на дані (§7).
   **Що перевірено для рядків T53/survey:** EuroLLM (ноут CPU) — прогін за замовчуванням байт-у-байт відтворює закомічений файл T53 (2 вікна), із вимкненим обертанням — ні; Qwen2.5-1.5B Q8_0 (ноут) — набір із вимкненим обертанням відрізняється від закомічених рядків T53 (EN `q4_0/f16`: +165.6 % проти +138.1 %); набір F16 (Kaggle CPU) — лише непрямо (плече H проходить, спроба 1 — ні); журнали CUDA-ядер T53 (Gemma-родина, Qwen2.5-7B) і журнали survey містять `init_rotation: CUDA0 rotation buffer`, тобто буфери обертання виділено; журнали CPU-наборів T53 таких рядків не мають (причину не встановлено). Для CUDA-рядків висновок «з обертанням» — з коду того ж піна й журналів, а не з порівняння чисел.
2. **W1.** Спроба 1 (як у PLAN §4, схеми без обертання) — **провал в обох моделях** (EuroLLM: 4 з 8 клітинок, max |δ| 0.0179; Qwen2.5-1.5B: 2 з 8, max |δ| 0.104 у клітинках колапсу). Спроба 2 (поправка B-A3, схема `hada` = обертання рушія, **той самий допуск τ**) — **пройдена в обох**:
   max |δ| = 0.0013 (EuroLLM) і 0.0013 (Qwen2.5-1.5B; клітинки колапсу: двигун +139.28 % / +179.40 %, симулятор +139.34 % / +179.45 %). Для EuroLLM ідея сформована з даних, що я вже бачив (її проходження — не незалежний тест); **для Qwen2.5-1.5B — перший тест на даних, не використаних для формування ідеї.**
   Плече P (без обертання проти двигуна з вимкненим обертанням) також збігається — див. §4.
3. **M1 спростовано прямо двигуном** (це не залежить від спроби 2): рядки T53 з обертанням колапсують (Qwen2.5-1.5B: +138.1 % EN на Q8_0, +139.3 % на F16), і набір із вимкненим обертанням теж (+165.6 %); симуляторні входи M1h (обидві моделі Qwen) спираються на B-A3. **M2 спростовано** допущеними рядками survey (Qwen3-8B-Base не колапсує; офіційний вердикт за B-A2 — з ними), без рядків survey — підтверджено: «колапс виміряно у Qwen2.5, а не в родині Qwen». **M3** — описово, Spearman 0.78.
4. **Для статті:** називати типи кешу «llama.cpp q4_0 (з обертанням уваги, ввімкненим за замовчуванням у v1.2.0)»; без обертання шкода q4_0 на K у EuroLLM у 4–6 разів більша (двигун, §4), отже висновок «q4_0 нешкідливий» залежить від налаштування обертання (з якого релізу воно за замовчуванням — не встановлено; §6, §8).

## Оновлення 19.12 (вечір): рішення власника й їх виконання (пп. 1–8)

*Цей блок пишеться поступово; кожен рядок має стан станом на час запису (за годинником ноута). Те, що вже зроблено за попереднім повідомленням, лише позначено.*

| п. | що | стан | де |
|---|---|---|---|
| 1 | Рядки Qwen2.5-7B (CUDA) і якір 7B із C5 (Colab) рахуються з позначкою «V2 за A4 (постфактум); V4 пройдено; llama.cpp ≈ fp32-подібний еталон до 0.0008», **поза заголовковими підрахунками** | **зроблено** в позначці erratum (п. 6); у цьому звіті позначка стоїть у таблиці on/off (`rotation_table.md`) і в §9 | `REALKV_REPORT.md` erratum E1; `rotation_table.md` |
| 2 | Erratum до `REALKV_REPORT.md` окремим розділом на початку: T53 міряв llama.cpp **з обертанням K (і квантованого V), увімкненим за замовчуванням**; числа не змінено; підпис рушія → «llama.cpp 7b923e6, attn-rot on (default)»; `paper/` не редагувалась, формулювання для статті — пропозиція (§6) | **зроблено** (коміт `11835e2`, 19.12 16:36 EET) | `REALKV_REPORT.md`, розділ «Erratum E1» перед §0 |
| 3 | Реліз: коміт, що додав обертання кешу й `LLAMA_ATTN_ROT_DISABLE`; перший тег; чи є параметр у `llama.h` або прапорець CLI | **зроблено**, див. «Реліз» нижче | `diag/engine_attn_rotation_history.json` (команди й посилання) |
| 4 | Повтор із вимкненим обертанням: Gemma-2-9B-IT, MamayLM, BgGPT-9B, Qwen2.5-7B на Kaggle GPU; контролі з обертанням у тому самому ядрі; P1–P5 окремо для «rot on» і «rot off» | **поправка B-A5 закомічена до даних** (`caf67d5`, 16:24); ядро `tenzo-ggmlbridge-rotoff-pair` готове (`60a35b4`) — стан запуску див. «GPU» нижче | `PLAN.md` B-A5; `notebooks/kaggle_ggmlbridge_rotoff.py`, `notebooks/kaggle_jobs/ggmlbridge_rotoff_pair.json` |
| 5 | Третя модель для W1 (плечі H і P): OLMo-2-1B, двигун на ноуті rot on/off, симулятор `hada` і без обертання | поправка B-A5 (`caf67d5`, виправлення `aa2db91`); ядро симулятора запущено 16:37; двигун on/off рахується на ноуті — стан див. §4.5 | `scripts/ggmlbridge_olmo_w1.py` |
| 6 | Окрема таблиця з ІД «rot off проти rot on» (один рушій, один пристрій) для перевірки «обертання знижує шкоду EN, а не UK: R +8.9 → +40.7 п.п. на Qwen2.5-1.5B» | скрипт готовий (`f29f199`); числа — §4.6 | `scripts/ggmlbridge_rotation_table.py` → `rotation_table.{csv,md}` |
| 7 | Qwen2.5-0.5B (ноут CPU) і Qwen2.5-3B (Kaggle GPU у межах 4 год): сітка C плану E13, у форматі §6 плану; хеш плану E13 — у поправці | **поправка B-A6 закомічена до даних** (`23026a7`, 16:32; план E13 `142bf18`, sha256 файлу `087cb48f…`); `n_kv_head` обох = 2 (з `config.json`) | `PLAN.md` B-A6; `scripts/ggmlbridge_e13_csv.py`; §4.7 |
| 8 | Після цього блоку: звіт, коміт, push, чистий `git status`, СТОП | у кінці | — |

### Реліз (п. 3), стисло

- Коміт, що додав обертання кешу й змінну `LLAMA_ATTN_ROT_DISABLE`: `744c0c7310aa…` («llama : rotate activations for better quantization (#21038)», 2026-04-01). Перший тег із ним — **`b8624`** (2026-04-01); перший «семантичний» тег — **`v0.1.0`** (2026-08-17). Пін `7b923e6` = `v1.2.0` = `b13368`.
- Обертання K і V — **за замовчуванням** для квантованих типів кешу (K: також `head_k % 64 == 0`), з цього ж коміту. У піні змінна читається в `src/llama-kv-cache.cpp:302-308`; `n_rot_k` = 64 (для голови 64), 128 (128), 256 (256); `n_rot_v` = 64.
- **Публічного параметра в `include/llama.h` і прапорця CLI немає** (пошук по `include/`, `common/`, `tools/`, `examples/`, `docs/` нічого не дав). Є лише змінна середовища та **внутрішня** функція `llama_model_set_attn_rot(llama_model*, bool)` в `src/llama-ext.h:134-136` («useful for testing purposes»), додана в `a17e94d229fc…` (2026-10-13; перший тег `b11596`).
- Пін `v1.2.0` тримає це як і раніше; клон `~/tenzo-refs/llama.cpp` розмілкішено (`git fetch --unshallow --tags`) для цього пошуку. Повні команди й вивід — у `diag/engine_attn_rotation_history.json`.

## 0. Стан блоків

| блок | стан | де / на чому | коміти |
|---|---|---|---|
| B0 розбір V2 Qwen2.5-7B | **виконано**: §11 у `REALKV_REPORT.md`; V4 7B пройдено (CPU) | аналіз `scripts/ggmlbridge_b0.py`, `scripts/ggmlbridge_v4_7b.py`, `b0/`; V4: Kaggle CPU `tenzo-ggmlbridge-v4cpu7b`, 0 GPU-год | `e703f71`, `7ff41cc`, `4803407`, `7201e06` |
| B1 план мосту | **виконано**: `PLAN.md` закомічено до будь-якого `ggml:*`-скора; поправки B-A1, B-A2 (до даних), **B-A3 (після провалу W1, спроба 1)**, B-A4 (описова, після побачених рядків абляцій) — окремими комітами до даних, яких стосуються | — | `9287415`, `ee98063`, `a552d6c`, `9a38dcd`, `7235a37` |
| B2 код | **виконано**: схеми `ggml:*`/`cmp:*` і `ggml:*:hada[:norm]`; T0 проти справжнього ggml (**PASS**, 0 з 19 136 512), **T0b** проти справжньої FWHT-операції ggml (**PASS**, 0 з 191 365 120); правило 4 (**16/16 байт-у-байт**, обидва режими, повторено після B-A3) | `python/tenzo/kv/ggml_quant.py`, `python/tests/test_ggml_quant.py`, `tools/ggml_quant_ref/`, `scripts/ggmlbridge_rule4_check.py` | `ee98063`, `a552d6c`, `1aa7515` |
| B2 прогони | **виконано** (Kaggle CPU ×5 ядер симулятора, ноут: EuroLLM ×2 набори; двигун з вимкненим обертанням ×2 набори, ноут) — §3 | — | `33f6c3c`, `373db07`, `52662b9`, `a4500bb`, `48406ee` |
| W1, абляції, M1–M3 | **виконано** (§4) | `scripts/ggmlbridge_analyze.py` (константи з PLAN), `w1.json`, `table_bridge.csv`, `verdict_bridge.json`, `tables_bridge.md`, `fig_bridge_R_vs_rel_en.{png,pdf}` | див. `git log` |
| діагностики K | **виконано** (§5), описово | `scripts/ggmlbridge_kstats.py`, `diag/` | див. `git log` |
| B3 звіт | цей файл | — | — |

## 1. B0 — розбір V2 Qwen2.5-7B (стисло; повний текст — `REALKV_REPORT.md` §11)

Числа й вердикти інших розділів T53 не змінено, статус рядків 7B у `validation/v2_status.json` не змінено (рішення за власником).

- **Еталони V2 різнорідні:** Qwen2.5-1.5B і EuroLLM перевірені проти HF **fp32**, три Gemma-моделі і 7B — проти HF **legacy** (bf16-активації). 7B: 0.95376 EN / 0.96287 UK проти legacy (провал);
  проти legacy32 (A4, еталон обрано **після** провалу) — 1.00000 / 1.00077.
- **Трикутник:** розрив llama.cpp—legacy у 7B на 100% / 102% пояснюється розривом legacy—fp32-подібний (+4.85% / +3.94%); llama.cpp і fp32-подібний збігаються до 0.0000 / 0.0008.
  Ті самі вимірювання на Qwen2.5-1.5B: legacy вище за fp32 на +0.5…+2.4%, **контрфактично** 1.5B теж провалила б V2 проти legacy на UK (0.983 / 0.978); EuroLLM: ≈ 0. Механізм не встановлено.
- **Токени (7B, 712 / 1853):** llama.cpp vs legacy32 r = 0.9999 / 0.9997, середнє |Δ| 0.03 нат; проти legacy r = 0.97 / 0.96, важкохвостий розподіл, не BOS.
- **V4 7B (A6, CPU-ядро): PASS** — CPU/CUDA `f16/f16` 0.99964 / 0.99995; сигнатура тензорів GGUF = аудит ядра `pair`; колапс K `q4_0` відтворюється на CPU (+137.9% / +252.6% проти CUDA +138.4% / +254.2%).
- **Вердикти 7B (P1–P4):** з базою legacy32 жоден не змінюється (запас P1: верхня межа 0.172 проти 0.2); зміна P1 при базі legacy — артефакт змішування режимів.
- **Рекомендація (рішення власника):** рахувати рядки 7B з позначкою «V2 за A4 (постфактум), V4 пройдено», поза заголовковими підрахунками; аргументи за й проти — у §11.6.

## 2. B1/B2 — що зроблено в коді, перевірки до даних

- **Схеми.** `ggml:<K>:<V>[:rot][:prerope][:norm]`, K,V ∈ {f16, q8_0, q4_0}; `cmp:uint4:f16[:norm]`. Примітиви — fp32, блоки по 32 уздовж каналів однієї голови; числа з коду ggml на піні `7b923e6` (файл:рядок у `PLAN.md` §1).
- **T0 (`python/tests/test_ggml_quant.py`, результат `t0/t0_ggml_quant.json`).** Проти справжнього ggml (обгортка `tools/ggml_quant_ref`, шлях `ggml_get_type_traits_cpu(t)->from_float`, тобто той, що записує кеш) на 10 розподілах × 2 097 152 елементів
  (нормальний, Student-t(2), «як K у Qwen» з викидами, нулі, сталі блоки, змушений знак максимуму, нічиї максимумів, точні межі кодів ± 1 ulp, субнормальні масштаби, широкий динамічний діапазон):
  **q4_0 (шляхи `cpu` і `ref`), q8_0 (`cpu`) і f16 — 0 розбіжностей із 19 136 512 елементів.** Для q8_0 проти портативного `ref` розбіжності є (64 036; 24% на наборі «межі кодів»): `ref` використовує `id = 1/d` і округлення
  «половина від нуля», а AVX-шлях кешу — `127/max` і «половина до парного»; кеш пише саме AVX-шлях, на нього й орієнтована схема. Також перевірено: перестановка `norm` збігається зі `permute` конвертера (`conversion/llama.py:177`);
  блоки не залежать від форми тензора; хук `k_proj` для `prerope` спрацьовує в шарово-мажорному циклі й знімається наступною схемою.
- **Перший прогін T0 не пройшов** (за PLAN §3 це зупиняє міст до виправлення): q8_0/`cpu` дав 3 розбіжності (Student-t(2): 1, широкий діапазон: 2; max |Δ| 1.04). Причина: `127.0 / mx` у torch рахується як `reciprocal(mx) · 127` (два округлення), а в C — одне fp32-ділення
  `127.f / max`. Виправлено на одне ділення (так само для `1/d` у q4_0), повторний прогін — 0 розбіжностей. Жодного скора з моделей до виправлення не існувало.
- **Правило 4 (`results/2026-12-19_ggmlbridge/rule4/`).** «До»-файли (коміт `7ff41cc`, до будь-якої правки `python/tenzo/kv`): Qwen2.5-0.5B, 2 вікна EN/UK, схеми `fp,tenzo_int8,S2,S3,S9,S3+s4r32,S3V4,KV8:S3`, режими `legacy32` і `legacy`.
  Після правок (`ggml_quant.py`, адитивна гілка `HFRunner.set_scheme`, імпорт) той самий виклик: **16/16 файлів побайтово однакові в обох режимах** (`rule4_check.json`, `cmp`).
- **Порівняння пристроїв (правило 2) виконано** — §3: CPU Kaggle-ядер симулятора (Xeon @ 2.20 GHz) збігається з рядком CPU у заголовках двигунного набору `cpu-f16` T53, крім ядра `simh-qwen15` (AMD EPYC 7B12; заміряно й описано в §3).
- **Знахідка після провалу W1: обертання уваги рушія (поправка B-A3).** `src/llama-kv-cache.cpp:302-345`: якщо тип кешу K (V) квантований і розмір голови кратний 64, перед записом кеш обертається матрицею Адамара (ортонормована Уолша—Адамара, `ggml_gen_hadamard`, `:23-57`):
  `n_rot_k` = 64, подвоюється, поки `head_dim % (2n) == 0` (для голови 64 — 64, для 128 — 128, для 192 — 64, для 256 — 256), `n_rot_v` = 64. У графі (`src/llama-graph.cpp:3549-3556`, `:3598-3600`) обертаються Q і K (перед записом, K після RoPE) та V, а вихід уваги обертається назад; на CPU операція — FWHT
  (`ggml/src/ggml-cpu/ops.cpp:12839-12913`; вибір по `GGML_HINT_SRC0_IS_HADAMARD`, `ggml-cpu.c:1368`). Змінна `LLAMA_ATTN_ROT_DISABLE=1` вимикає. Для кешу f16 обертання немає. **Перевірка двигуном** (`diag/engine_attn_rotation.json`, коміт `80e266c`): EuroLLM-1.7B Q8_0, EN-вікна 0–1, ноут CPU — запуск за замовчуванням дає **той самий** файл, що закомічений у T53
  (`n_rot_k = 128` у журналі), із `LLAMA_ATTN_ROT_DISABLE=1` — інший. Тобто T53 міряв кеш **з** обертанням.
- **Схема `ggml:<K>:<V>:hada[:norm]`** (`python/tenzo/kv/ggml_quant.py`: `fwht`, `n_rot_k`, `n_rot_v`): `K̂ = R(deq(Q(R K̃)))`, `R` — FWHT рушія (`x·(1.0f/sqrtf n)`, далі «метелики» `len = 1, 2, 4, …`, усе fp32, байт-у-байт та сама послідовність операцій), `K̃` — K у порядку каналів кешу (`norm` для EuroLLM: рушій обертає в переставленому базисі, а `R` не комутує з перестановкою);
  V — те саме з `n_rot_v = 64`; обертання лише якщо тип квантований. **T0b** (`tools/ggml_quant_ref/ggml_hadamard_ref`: справжній `ggml_mul_mat` з `GGML_HINT_SRC0_IS_HADAMARD`): FWHT симулятора = справжня FWHT-операція ggml **побітово** для n ∈ {64, 128, 256} на 10 розподілах, і весь шлях K (голови 64 і 128), V (голова 128, n = 64) та `hada+norm` = ланцюжок
  справжніх операцій (FWHT → `q4_0`/`q8_0` `cpu` → FWHT) побітово: **0 розбіжностей із 191 365 120 порівняних елементів**; шлях FWHT проти щільного множення матриць ggml — найбільша відносна різниця 3.6·10⁻⁷ (`t0/t0_ggml_quant.json`). Правило 4 повторено після правки: 16/16 файлів байт-у-байт.

## 3. Прогони: пристрої, режими, тривалість (правило 2)

Усі ядра Kaggle — **CPU** (0 GPU-годин), коміт ядра записаний у `kernel_meta_*.json`; рядок CPU — з `lscpu` ядра.

| набір | рушій / бекенд | ваги | режим | пристрій | тривалість | де лежить |
|---|---|---|---|---|---|---|
| Qwen2.5-1.5B, 12 схем без обертання (W1 спроба 1, абляції A–F) | `tenzo.kv` `HFRunner`, CPU | bf16-значення | `legacy32` | Kaggle CPU, Xeon @ 2.20 GHz, ядро `tenzo-ggmlbridge-sim-qwen15`, коміт `ee98063` | 7957 с | `sim/qwen2.5-1.5b.cpu.legacy32/` |
| Qwen2.5-1.5B, 6 схем `hada` (W1 плече H, B′, E) | те саме | те саме | `legacy32` | Kaggle CPU, **AMD EPYC 7B12**, ядро `tenzo-ggmlbridge-simh-qwen15`, коміт `ab298e5` | 3318 с | `sim/qwen2.5-1.5b.cpu.legacy32.hada/` |
| Qwen2.5-0.5B, 12 схем (лише симулятор, «W1 not run») | те саме | те саме | `legacy32` | Kaggle CPU, Xeon @ 2.20 GHz, `tenzo-ggmlbridge-sim-qwen05`, `ee98063` | 2743 с | `sim/qwen2.5-0.5b.cpu.legacy32/` |
| Qwen2.5-0.5B, 6 схем `hada` | те саме | те саме | `legacy32` | Kaggle CPU, Xeon @ 2.20 GHz, `tenzo-ggmlbridge-simh-qwen05`, `ab298e5` | 1426 с | `sim/qwen2.5-0.5b.cpu.legacy32.hada/` |
| EuroLLM-1.7B, 12 схем (`:norm` на K) | те саме | те саме | `legacy32` | ноут CPU i3-1215U (як і його двигунний набір, B-A1); пік пам'яті ≈ 5.0–5.3 ГБ | 4579 с | `sim/eurollm-1.7b.cpu.legacy32/` |
| EuroLLM-1.7B, 6 схем `hada` (`:norm`) | те саме | те саме | `legacy32` | ноут CPU i3-1215U | 2344 с | `sim/eurollm-1.7b.cpu.legacy32.hada/` |
| двигун, обертання **ввімкнене** (T53, не перераховувалось) | llama.cpp `7b923e6`, CPU, FA, tiled-ядро | F16 (Qwen2.5-1.5B; Kaggle CPU Xeon @ 2.20 GHz, `cpu-f16`), Q8_0 (Qwen2.5-1.5B і EuroLLM; ноут i3-1215U) | fp32-активації | див. заголовки score-файлів | — | `results/2026-12-19_realkv/scores/flores32/` |
| двигун, обертання **вимкнене** (`LLAMA_ATTN_ROT_DISABLE=1`, B-A3 п. 5) | те саме | Q8_0 (Qwen2.5-1.5B, EuroLLM) | fp32-активації | ноут i3-1215U, 6 потоків, `n_ctx = n_ubatch = 512`, ті самі ids і аргументи, що в T53 | EuroLLM ≈ 1720 с (04:10–04:38 EET); Qwen2.5-1.5B ≈ 2550 с (04:38–05:21 EET) | `engine_norot/` |

**Що тут не збігається за пристроєм, і що з цього випливає.**
- Ядро `simh-qwen15` потрапило на **AMD EPYC 7B12**, а не на Xeon, де йшли перше ядро 1.5B і двигунний набір F16. Заміряно на `ggml:f16:f16` (база обох ядер, 32+32 вікна): відношення сумарних NLL EPYC/Xeon = 1.0000015 (EN) і 1.0000002 (UK), найбільше |ΔNLL вікна| 0.039 і 0.026 нат,
  середнє |Δlp| 3·10⁻⁴ — файли **не** байт-у-байт однакові (для 0.5B і EuroLLM, де CPU збігся, бази байт-у-байт однакові). Клітинки плеча H для Qwen2.5-1.5B беруть базу **власного** ядра (EPYC), двигунний набір — Xeon; різниця пристроїв мала порівняно з допуском (τ ≥ 0.005, а вона ~10⁻⁶ у відношенні), але **рядки A (Xeon) і B′ (EPYC) однієї моделі з різних ядер** — це сказано в позначці рядка.
- Вторинний двигунний набір Qwen2.5-1.5B (Q8_0, ноут) порівнюється із симулятором на Kaggle CPU: вага й пристрій інші; результат повідомляється й не впливає на вердикт (PLAN §4).
- Рушій на ноуті для пари «обертання ввімкнене/вимкнене» — той самий бінарник, ті самі ваги, пристрій, ids, потоки; різниця лише в змінній середовища. База `f16/f16` (кеш без квантизації) у наборі off **байт-у-байт** збігається з базою T53 (EuroLLM; Qwen — див. §4).

## 4. W1, абляції, M1–M3

Усі числа цього розділу — з повних файлів, `scripts/ggmlbridge_analyze.py` (константи з PLAN: τ = 0.005 при rel двигуна < 10 %, τ = 0.02 інакше; колапс = нижня межа 95 % ІД `rel_EN` вище +10 п.п.; парний bootstrap за вікнами, 10 000, seed 0).
Повні таблиці й CSV: `tables_bridge.md`, `table_bridge.csv`, `w1.json`, `verdict_bridge.json`. Усюди «двигун» = llama.cpp `7b923e6`, CPU, FA, tiled-ядро; «симулятор» = `tenzo.kv` `HFRunner`, CPU, `legacy32`, ваги bf16-значення; позначка ваги й пристрою біля кожного набору — §3.

### 4.1 W1 — шлюз «симулятор відтворює двигун»

| модель (первинний двигунний набір) | спроба 1 (PLAN §4: схеми без обертання проти двигуна за замовчуванням) | спроба 2, плече H — **вирішує** (`hada` проти двигуна за замовчуванням) | плече P — повідомляється (без обертання проти двигуна з `LLAMA_ATTN_ROT_DISABLE=1`) |
|---|---|---|---|
| Qwen2.5-1.5B (F16-ваги, Kaggle CPU Xeon) | **провал**: max \|δ\| 0.104; поза τ дві клітинки колапсу EN (`q4_0/f16`: двигун +139.28 %, симулятор +165.53 %; `q4_0/q4_0`: +141.28 % проти +165.61 %) | **пройдено**: max \|δ\| 0.00126; колапсні клітинки +139.34 % проти +139.28 % (EN) і +179.45 % проти +179.40 % (UK) | **пройдено**: max \|δ\| 0.00156 (набір Q8_0, ноут: +165.60 % двигун, +165.53 % симулятор) |
| EuroLLM-1.7B (Q8_0, ноут CPU) | **провал**: max \|δ\| 0.0179; 4 з 8 клітинок поза τ (усі з `q4_0` на K) | **пройдено**: max \|δ\| 0.00130 | **пройдено**: max \|δ\| 0.00193 (двигун +1.178 %, симулятор +1.115 %) |

**W1 спроба 1: провал (обидві моделі). W1 спроба 2: пройдена (плече H в обох моделях). Плече P також пройдено в обох.** Допуск і правило не змінювались між спробами. Для EuroLLM поправка B-A3 сформована після погляду на її рядки, тож її прохід — не незалежний тест; для Qwen2.5-1.5B прохід — перший тест на даних, не використаних для формування ідеї (§7, п. 9).
Вторинний двигунний набір Qwen2.5-1.5B (Q8_0, ноут; симулятор на Kaggle CPU) також у межах τ у спробі 2 (max \|δ\| 0.0084, `q4_0/q4_0` EN, τ = 0.02), у спробі 1 — провал тих самих двох клітинок (0.109, 0.106).
Усі клітинки (спроба 1, плече H, плече P; первинні й вторинні набори) з довірчими інтервалами δ:

#### Qwen2.5-1.5B

**Спроба 1 (схеми без обертання проти рядків двигуна за замовчуванням)** — engine `qwen2.5-1.5b.cpu.f16`, simulator `qwen2.5-1.5b.cpu.legacy32`; завершено: True; **НЕ пройдено**; max |δ| = 0.10409
двигун: llama.cpp 7b923e6, FA=1; cpu; ваги F16; engine fp32 activations; CPU: Intel(R) Xeon(R) CPU @ 2.20GHz. Симулятор: tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); Kaggle CPU: Intel(R) Xeon(R) CPU @ 2.20GHz.

| конфігурація K/V | мова | схема симулятора | rel двигуна, % | rel симулятора, % | δ = ln ρ_sim − ln ρ_eng [95% CI] | τ | у межах |
|---|---|---|---|---|---|---|---|
| q4_0/f16 | EN | `ggml:q4_0:f16` | +139.28 | +165.53 | +0.10409 [+0.08397, +0.12531] | 0.02 | **ні** |
| q4_0/f16 | UK | `ggml:q4_0:f16` | +179.40 | +174.80 | -0.01659 [-0.03130, -0.00198] | 0.02 | так |
| f16/q4_0 | EN | `ggml:f16:q4_0` | +0.08 | +0.28 | +0.00202 [+0.00044, +0.00382] | 0.005 | так |
| f16/q4_0 | UK | `ggml:f16:q4_0` | +0.33 | +0.61 | +0.00272 [+0.00039, +0.00506] | 0.005 | так |
| q4_0/q4_0 | EN | `ggml:q4_0:q4_0` | +141.28 | +165.61 | +0.09608 [+0.07123, +0.12078] | 0.02 | **ні** |
| q4_0/q4_0 | UK | `ggml:q4_0:q4_0` | +180.50 | +174.98 | -0.01987 [-0.03400, -0.00541] | 0.02 | так |
| q8_0/q8_0 | EN | `ggml:q8_0:q8_0` | +0.02 | -0.02 | -0.00036 [-0.00139, +0.00067] | 0.005 | так |
| q8_0/q8_0 | UK | `ggml:q8_0:q8_0` | +0.34 | +0.34 | -0.00009 [-0.00184, +0.00169] | 0.005 | так |

**Спроба 1, вторинний набір** — engine `qwen2.5-1.5b.cpu.q8_0`, simulator `qwen2.5-1.5b.cpu.legacy32`; завершено: True; **НЕ пройдено**; max |δ| = 0.10916
двигун: llama.cpp 7b923e6, FA=1; cpu; ваги Q8_0; engine fp32 activations; CPU: 12th Gen Intel(R) Core(TM) i3-1215U. Симулятор: tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); Kaggle CPU: Intel(R) Xeon(R) CPU @ 2.20GHz.

| конфігурація K/V | мова | схема симулятора | rel двигуна, % | rel симулятора, % | δ = ln ρ_sim − ln ρ_eng [95% CI] | τ | у межах |
|---|---|---|---|---|---|---|---|
| q4_0/f16 | EN | `ggml:q4_0:f16` | +138.07 | +165.53 | +0.10916 [+0.08869, +0.13013] | 0.02 | **ні** |
| q4_0/f16 | UK | `ggml:q4_0:f16` | +178.81 | +174.80 | -0.01449 [-0.02868, -0.00058] | 0.02 | так |
| f16/q4_0 | EN | `ggml:f16:q4_0` | -0.00 | +0.28 | +0.00285 [+0.00110, +0.00489] | 0.005 | так |
| f16/q4_0 | UK | `ggml:f16:q4_0` | +0.22 | +0.61 | +0.00383 [+0.00145, +0.00612] | 0.005 | так |
| q4_0/q4_0 | EN | `ggml:q4_0:q4_0` | +138.95 | +165.61 | +0.10579 [+0.08484, +0.12797] | 0.02 | **ні** |
| q4_0/q4_0 | UK | `ggml:q4_0:q4_0` | +178.53 | +174.98 | -0.01284 [-0.02446, -0.00056] | 0.02 | так |
| q8_0/q8_0 | EN | `ggml:q8_0:q8_0` | +0.03 | -0.02 | -0.00050 [-0.00169, +0.00065] | 0.005 | так |
| q8_0/q8_0 | UK | `ggml:q8_0:q8_0` | +0.27 | +0.34 | +0.00064 [-0.00124, +0.00264] | 0.005 | так |

**Спроба 2, плече H (схеми `hada` проти рядків двигуна за замовчуванням) — вирішує** — engine `qwen2.5-1.5b.cpu.f16`, simulator `qwen2.5-1.5b.cpu.legacy32.hada`; завершено: True; **пройдено**; max |δ| = 0.00126
двигун: llama.cpp 7b923e6, FA=1; cpu; ваги F16; engine fp32 activations; CPU: Intel(R) Xeon(R) CPU @ 2.20GHz. Симулятор: tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); Kaggle CPU: AMD EPYC 7B12.

| конфігурація K/V | мова | схема симулятора | rel двигуна, % | rel симулятора, % | δ = ln ρ_sim − ln ρ_eng [95% CI] | τ | у межах |
|---|---|---|---|---|---|---|---|
| q4_0/f16 | EN | `ggml:q4_0:f16:hada` | +139.28 | +139.34 | +0.00025 [-0.00097, +0.00149] | 0.02 | так |
| q4_0/f16 | UK | `ggml:q4_0:f16:hada` | +179.40 | +179.45 | +0.00021 [-0.00057, +0.00092] | 0.02 | так |
| f16/q4_0 | EN | `ggml:f16:q4_0:hada` | +0.08 | +0.08 | -0.00003 [-0.00053, +0.00048] | 0.005 | так |
| f16/q4_0 | UK | `ggml:f16:q4_0:hada` | +0.33 | +0.33 | +0.00002 [-0.00031, +0.00036] | 0.005 | так |
| q4_0/q4_0 | EN | `ggml:q4_0:q4_0:hada` | +141.28 | +140.97 | -0.00126 [-0.00534, +0.00166] | 0.02 | так |
| q4_0/q4_0 | UK | `ggml:q4_0:q4_0:hada` | +180.50 | +180.33 | -0.00058 [-0.00160, +0.00033] | 0.02 | так |
| q8_0/q8_0 | EN | `ggml:q8_0:q8_0:hada` | +0.02 | +0.03 | +0.00006 [-0.00006, +0.00018] | 0.005 | так |
| q8_0/q8_0 | UK | `ggml:q8_0:q8_0:hada` | +0.34 | +0.34 | -0.00006 [-0.00014, +0.00003] | 0.005 | так |

**Спроба 2, плече H, вторинний набір** — engine `qwen2.5-1.5b.cpu.q8_0`, simulator `qwen2.5-1.5b.cpu.legacy32.hada`; завершено: True; **пройдено**; max |δ| = 0.00844
двигун: llama.cpp 7b923e6, FA=1; cpu; ваги Q8_0; engine fp32 activations; CPU: 12th Gen Intel(R) Core(TM) i3-1215U. Симулятор: tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); Kaggle CPU: AMD EPYC 7B12.

| конфігурація K/V | мова | схема симулятора | rel двигуна, % | rel симулятора, % | δ = ln ρ_sim − ln ρ_eng [95% CI] | τ | у межах |
|---|---|---|---|---|---|---|---|
| q4_0/f16 | EN | `ggml:q4_0:f16:hada` | +138.07 | +139.34 | +0.00532 [-0.00226, +0.01325] | 0.02 | так |
| q4_0/f16 | UK | `ggml:q4_0:f16:hada` | +178.81 | +179.45 | +0.00231 [-0.00299, +0.00735] | 0.02 | так |
| f16/q4_0 | EN | `ggml:f16:q4_0:hada` | -0.00 | +0.08 | +0.00080 [-0.00006, +0.00164] | 0.005 | так |
| f16/q4_0 | UK | `ggml:f16:q4_0:hada` | +0.22 | +0.33 | +0.00112 [-0.00040, +0.00257] | 0.005 | так |
| q4_0/q4_0 | EN | `ggml:q4_0:q4_0:hada` | +138.95 | +140.97 | +0.00844 [+0.00077, +0.01609] | 0.02 | так |
| q4_0/q4_0 | UK | `ggml:q4_0:q4_0:hada` | +178.53 | +180.33 | +0.00645 [+0.00097, +0.01230] | 0.02 | так |
| q8_0/q8_0 | EN | `ggml:q8_0:q8_0:hada` | +0.03 | +0.03 | -0.00008 [-0.00085, +0.00065] | 0.005 | так |
| q8_0/q8_0 | UK | `ggml:q8_0:q8_0:hada` | +0.27 | +0.34 | +0.00068 [-0.00013, +0.00146] | 0.005 | так |

**Спроба 2, плече P (схеми без обертання проти двигуна з `LLAMA_ATTN_ROT_DISABLE=1`) — повідомляється** — engine `qwen2.5-1.5b.cpu.q8_0.norot`, simulator `qwen2.5-1.5b.cpu.legacy32`; завершено: True; **пройдено**; max |δ| = 0.00156
двигун: llama.cpp 7b923e6, FA=1; cpu; ваги Q8_0; engine fp32 activations; CPU: 12th Gen Intel(R) Core(TM) i3-1215U. Симулятор: tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); Kaggle CPU: Intel(R) Xeon(R) CPU @ 2.20GHz.

| конфігурація K/V | мова | схема симулятора | rel двигуна, % | rel симулятора, % | δ = ln ρ_sim − ln ρ_eng [95% CI] | τ | у межах |
|---|---|---|---|---|---|---|---|
| q4_0/f16 | EN | `ggml:q4_0:f16` | +165.60 | +165.53 | -0.00029 [-0.00368, +0.00329] | 0.02 | так |
| q4_0/f16 | UK | `ggml:q4_0:f16` | +174.50 | +174.80 | +0.00109 [-0.00065, +0.00280] | 0.02 | так |
| f16/q4_0 | EN | `ggml:f16:q4_0` | +0.13 | +0.28 | +0.00156 [-0.00020, +0.00346] | 0.005 | так |
| f16/q4_0 | UK | `ggml:f16:q4_0` | +0.49 | +0.61 | +0.00111 [+0.00027, +0.00196] | 0.005 | так |
| q4_0/q4_0 | EN | `ggml:q4_0:q4_0` | +165.32 | +165.61 | +0.00110 [-0.00225, +0.00436] | 0.02 | так |
| q4_0/q4_0 | UK | `ggml:q4_0:q4_0` | +174.77 | +174.98 | +0.00074 [-0.00150, +0.00311] | 0.02 | так |
| q8_0/q8_0 | EN | `ggml:q8_0:q8_0` | -0.02 | -0.02 | +0.00005 [-0.00064, +0.00074] | 0.005 | так |
| q8_0/q8_0 | UK | `ggml:q8_0:q8_0` | +0.32 | +0.34 | +0.00018 [-0.00055, +0.00097] | 0.005 | так |

#### EuroLLM-1.7B

**Спроба 1 (схеми без обертання проти рядків двигуна за замовчуванням)** — engine `eurollm-1.7b.cpu.q8_0`, simulator `eurollm-1.7b.cpu.legacy32`; завершено: True; **НЕ пройдено**; max |δ| = 0.01788
двигун: llama.cpp 7b923e6, FA=1; cpu; ваги Q8_0; engine fp32 activations; CPU: 12th Gen Intel(R) Core(TM) i3-1215U. Симулятор: tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); laptop CPU: 12th Gen Intel(R) Core(TM) i3-1215U.

| конфігурація K/V | мова | схема симулятора | rel двигуна, % | rel симулятора, % | δ = ln ρ_sim − ln ρ_eng [95% CI] | τ | у межах |
|---|---|---|---|---|---|---|---|
| q4_0/f16 | EN | `ggml:q4_0:f16:norm` | +0.26 | +1.12 | +0.00851 [+0.00540, +0.01135] | 0.005 | **ні** |
| q4_0/f16 | UK | `ggml:q4_0:f16:norm` | +0.41 | +1.59 | +0.01175 [+0.00821, +0.01527] | 0.005 | **ні** |
| f16/q4_0 | EN | `ggml:f16:q4_0` | -0.04 | +0.14 | +0.00188 [+0.00048, +0.00321] | 0.005 | так |
| f16/q4_0 | UK | `ggml:f16:q4_0` | -0.11 | +0.13 | +0.00241 [+0.00080, +0.00404] | 0.005 | так |
| q4_0/q4_0 | EN | `ggml:q4_0:q4_0:norm` | +0.25 | +1.40 | +0.01141 [+0.00891, +0.01385] | 0.005 | **ні** |
| q4_0/q4_0 | UK | `ggml:q4_0:q4_0:norm` | +0.31 | +2.12 | +0.01788 [+0.01507, +0.02060] | 0.005 | **ні** |
| q8_0/q8_0 | EN | `ggml:q8_0:q8_0:norm` | +0.02 | -0.00 | -0.00028 [-0.00085, +0.00029] | 0.005 | так |
| q8_0/q8_0 | UK | `ggml:q8_0:q8_0:norm` | +0.06 | -0.01 | -0.00078 [-0.00123, -0.00035] | 0.005 | так |

**Спроба 2, плече H (схеми `hada` проти рядків двигуна за замовчуванням) — вирішує** — engine `eurollm-1.7b.cpu.q8_0`, simulator `eurollm-1.7b.cpu.legacy32.hada`; завершено: True; **пройдено**; max |δ| = 0.00130
двигун: llama.cpp 7b923e6, FA=1; cpu; ваги Q8_0; engine fp32 activations; CPU: 12th Gen Intel(R) Core(TM) i3-1215U. Симулятор: tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); laptop CPU: 12th Gen Intel(R) Core(TM) i3-1215U.

| конфігурація K/V | мова | схема симулятора | rel двигуна, % | rel симулятора, % | δ = ln ρ_sim − ln ρ_eng [95% CI] | τ | у межах |
|---|---|---|---|---|---|---|---|
| q4_0/f16 | EN | `ggml:q4_0:f16:hada:norm` | +0.26 | +0.25 | -0.00005 [-0.00201, +0.00182] | 0.005 | так |
| q4_0/f16 | UK | `ggml:q4_0:f16:hada:norm` | +0.41 | +0.54 | +0.00130 [-0.00010, +0.00269] | 0.005 | так |
| f16/q4_0 | EN | `ggml:f16:q4_0:hada` | -0.04 | +0.00 | +0.00049 [-0.00055, +0.00152] | 0.005 | так |
| f16/q4_0 | UK | `ggml:f16:q4_0:hada` | -0.11 | -0.06 | +0.00048 [-0.00052, +0.00146] | 0.005 | так |
| q4_0/q4_0 | EN | `ggml:q4_0:q4_0:hada:norm` | +0.25 | +0.29 | +0.00040 [-0.00141, +0.00212] | 0.005 | так |
| q4_0/q4_0 | UK | `ggml:q4_0:q4_0:hada:norm` | +0.31 | +0.31 | +0.00002 [-0.00168, +0.00165] | 0.005 | так |
| q8_0/q8_0 | EN | `ggml:q8_0:q8_0:hada:norm` | +0.02 | -0.01 | -0.00034 [-0.00087, +0.00021] | 0.005 | так |
| q8_0/q8_0 | UK | `ggml:q8_0:q8_0:hada:norm` | +0.06 | -0.01 | -0.00075 [-0.00114, -0.00036] | 0.005 | так |

**Спроба 2, плече P (схеми без обертання проти двигуна з `LLAMA_ATTN_ROT_DISABLE=1`) — повідомляється** — engine `eurollm-1.7b.cpu.q8_0.norot`, simulator `eurollm-1.7b.cpu.legacy32`; завершено: True; **пройдено**; max |δ| = 0.00193
двигун: llama.cpp 7b923e6, FA=1; cpu; ваги Q8_0; engine fp32 activations; CPU: 12th Gen Intel(R) Core(TM) i3-1215U. Симулятор: tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); laptop CPU: 12th Gen Intel(R) Core(TM) i3-1215U.

| конфігурація K/V | мова | схема симулятора | rel двигуна, % | rel симулятора, % | δ = ln ρ_sim − ln ρ_eng [95% CI] | τ | у межах |
|---|---|---|---|---|---|---|---|
| q4_0/f16 | EN | `ggml:q4_0:f16:norm` | +1.18 | +1.12 | -0.00063 [-0.00212, +0.00078] | 0.005 | так |
| q4_0/f16 | UK | `ggml:q4_0:f16:norm` | +1.79 | +1.59 | -0.00193 [-0.00339, -0.00042] | 0.005 | так |
| f16/q4_0 | EN | `ggml:f16:q4_0` | +0.31 | +0.14 | -0.00163 [-0.00256, -0.00064] | 0.005 | так |
| f16/q4_0 | UK | `ggml:f16:q4_0` | +0.15 | +0.13 | -0.00018 [-0.00104, +0.00071] | 0.005 | так |
| q4_0/q4_0 | EN | `ggml:q4_0:q4_0:norm` | +1.55 | +1.40 | -0.00146 [-0.00399, +0.00102] | 0.005 | так |
| q4_0/q4_0 | UK | `ggml:q4_0:q4_0:norm` | +2.00 | +2.12 | +0.00116 [-0.00109, +0.00349] | 0.005 | так |
| q8_0/q8_0 | EN | `ggml:q8_0:q8_0:norm` | -0.00 | -0.00 | -0.00003 [-0.00046, +0.00040] | 0.005 | так |
| q8_0/q8_0 | UK | `ggml:q8_0:q8_0:norm` | +0.01 | -0.01 | -0.00022 [-0.00064, +0.00020] | 0.005 | так |

Підсумок: спроба 1 — **False**; спроба 2 (плече H, обидві моделі) — **True**; плече P (повідомляється) — **True**.

### 4.2 Абляції (симулятор, `legacy32`, CPU; rel у %, R у п.п.; 95 % ІД — парний bootstrap за вікнами)

Рядки з позначкою «arm H passed» — схеми `hada` (обертання рушія), їхній вердикт-вхід — плече H моделі; «arm P passed» — схеми без обертання (плече P); «simulator only» — рандомізоване обертання S3, двигунного двійника немає; для Qwen2.5-0.5B двигунних даних у T53 немає («W1 not run»).
Рядки A і B′ Qwen2.5-1.5B — з різних ядер Kaggle (A: Xeon, B′: EPYC; §3). `fp` (без округлення f16) має `rel` ≈ 0 в усіх моделях (у CSV).
Тег: A = `q4_0` на K без обертання; B = + обертання S3; B_h = + обертання рушія (`hada`); C = `KV8:S2`/`KV8:S3` (тернарний квантизатор K, V INT8); D = K до RoPE; E = V/обидва/8 біт; F = сітка INT4 min-max замість `q4_0`.

| модель | id: схема | rel EN [CI] | rel UK [CI] | R [CI] | статус | позначка (ворота) | рушій; бекенд; ваги; режим; пристрій (правило 2) |
|---|---|---|---|---|---|---|---|
| qwen2.5-0.5b | A: `ggml:q4_0:f16` | +42.41 [+37.20, +48.30] | +70.49 [+67.42, +73.66] | +28.08 [+22.14, +33.56] | collapse | W1 not run (no llama.cpp data in T53) | tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); Kaggle CPU: Intel(R) Xeon(R) CPU @ 2.20GHz |
| qwen2.5-0.5b | B: `ggml:q4_0:f16:rot` | +49.75 [+41.53, +58.96] | +125.78 [+103.45, +150.57] | +76.03 [+49.84, +103.58] | collapse | W1 not run (no llama.cpp data in T53) | tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); Kaggle CPU: Intel(R) Xeon(R) CPU @ 2.20GHz |
| qwen2.5-0.5b | C_S2: `KV8:S2` | +150.13 [+141.07, +159.54] | +159.74 [+144.78, +177.94] | +9.61 [-7.87, +31.36] | collapse | W1 not run (no llama.cpp data in T53) | tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); Kaggle CPU: Intel(R) Xeon(R) CPU @ 2.20GHz |
| qwen2.5-0.5b | C_S3: `KV8:S3` | +147.66 [+136.69, +159.28] | +183.50 [+165.55, +202.27] | +35.84 [+15.62, +56.62] | collapse | W1 not run (no llama.cpp data in T53) | tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); Kaggle CPU: Intel(R) Xeon(R) CPU @ 2.20GHz |
| qwen2.5-0.5b | D: `ggml:q4_0:f16:prerope` | +33.35 [+29.01, +38.24] | +73.10 [+69.74, +76.48] | +39.75 [+34.43, +44.84] | collapse | W1 not run (no llama.cpp data in T53) | tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); Kaggle CPU: Intel(R) Xeon(R) CPU @ 2.20GHz |
| qwen2.5-0.5b | E_V: `ggml:f16:q4_0` | +0.23 [+0.11, +0.36] | +0.67 [+0.54, +0.81] | +0.44 [+0.25, +0.63] | no_collapse | W1 not run (no llama.cpp data in T53) | tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); Kaggle CPU: Intel(R) Xeon(R) CPU @ 2.20GHz |
| qwen2.5-0.5b | E_KV: `ggml:q4_0:q4_0` | +47.49 [+41.74, +54.02] | +73.27 [+69.99, +76.65] | +25.78 [+19.17, +31.73] | collapse | W1 not run (no llama.cpp data in T53) | tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); Kaggle CPU: Intel(R) Xeon(R) CPU @ 2.20GHz |
| qwen2.5-0.5b | E_8: `ggml:q8_0:q8_0` | +0.86 [+0.56, +1.19] | +2.71 [+2.28, +3.16] | +1.85 [+1.35, +2.35] | no_collapse | W1 not run (no llama.cpp data in T53) | tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); Kaggle CPU: Intel(R) Xeon(R) CPU @ 2.20GHz |
| qwen2.5-0.5b | E_K8: `ggml:q8_0:f16` | +0.87 [+0.56, +1.20] | +2.71 [+2.28, +3.15] | +1.84 [+1.35, +2.33] | no_collapse | W1 not run (no llama.cpp data in T53) | tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); Kaggle CPU: Intel(R) Xeon(R) CPU @ 2.20GHz |
| qwen2.5-0.5b | F: `cmp:uint4:f16` | +50.78 [+41.47, +60.70] | +110.11 [+97.56, +124.38] | +59.33 [+46.07, +72.98] | collapse | W1 not run (no llama.cpp data in T53) | tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); Kaggle CPU: Intel(R) Xeon(R) CPU @ 2.20GHz |
| qwen2.5-0.5b | B_h: `ggml:q4_0:f16:hada` | +46.68 [+39.83, +53.97] | +122.46 [+103.37, +144.37] | +75.78 [+54.39, +99.84] | collapse | W1 not run (no llama.cpp data in T53) | tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); Kaggle CPU: Intel(R) Xeon(R) CPU @ 2.20GHz |
| qwen2.5-0.5b | E_V_h: `ggml:f16:q4_0:hada` | -0.01 [-0.10, +0.07] | +0.25 [+0.18, +0.33] | +0.27 [+0.16, +0.38] | no_collapse | W1 not run (no llama.cpp data in T53) | tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); Kaggle CPU: Intel(R) Xeon(R) CPU @ 2.20GHz |
| qwen2.5-0.5b | E_KV_h: `ggml:q4_0:q4_0:hada` | +45.34 [+38.76, +52.28] | +122.24 [+103.26, +143.77] | +76.90 [+55.55, +100.73] | collapse | W1 not run (no llama.cpp data in T53) | tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); Kaggle CPU: Intel(R) Xeon(R) CPU @ 2.20GHz |
| qwen2.5-0.5b | E_8_h: `ggml:q8_0:q8_0:hada` | +0.45 [+0.25, +0.68] | +2.47 [+2.08, +2.90] | +2.02 [+1.56, +2.49] | no_collapse | W1 not run (no llama.cpp data in T53) | tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); Kaggle CPU: Intel(R) Xeon(R) CPU @ 2.20GHz |
| qwen2.5-0.5b | E_K8_h: `ggml:q8_0:f16:hada` | +0.44 [+0.24, +0.67] | +2.48 [+2.09, +2.90] | +2.04 [+1.59, +2.50] | no_collapse | W1 not run (no llama.cpp data in T53) | tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); Kaggle CPU: Intel(R) Xeon(R) CPU @ 2.20GHz |
| qwen2.5-1.5b | A: `ggml:q4_0:f16` | +165.53 [+156.95, +173.93] | +174.80 [+167.25, +182.67] | +9.27 [+0.08, +18.01] | collapse | arm P passed | tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); Kaggle CPU: Intel(R) Xeon(R) CPU @ 2.20GHz |
| qwen2.5-1.5b | B: `ggml:q4_0:f16:rot` | +151.91 [+140.77, +163.10] | +183.06 [+176.36, +189.64] | +31.15 [+18.74, +43.11] | collapse | simulator only (randomized rotation of S3, no engine counterpart) | tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); Kaggle CPU: Intel(R) Xeon(R) CPU @ 2.20GHz |
| qwen2.5-1.5b | C_S2: `KV8:S2` | +166.08 [+156.31, +176.33] | +207.06 [+199.02, +214.97] | +40.98 [+31.25, +50.50] | collapse | simulator only (ternary K quantizer S2, no engine counterpart) | tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); Kaggle CPU: Intel(R) Xeon(R) CPU @ 2.20GHz |
| qwen2.5-1.5b | C_S3: `KV8:S3` | +223.88 [+210.70, +237.10] | +271.50 [+260.94, +282.74] | +47.62 [+33.06, +62.22] | collapse | simulator only (randomized rotation of S3, no engine counterpart) | tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); Kaggle CPU: Intel(R) Xeon(R) CPU @ 2.20GHz |
| qwen2.5-1.5b | D: `ggml:q4_0:f16:prerope` | +167.65 [+158.39, +176.74] | +177.38 [+169.99, +185.05] | +9.74 [-0.09, +18.92] | collapse | arm P passed (validates the q4_0 primitive; no engine twin of this scheme) | tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); Kaggle CPU: Intel(R) Xeon(R) CPU @ 2.20GHz |
| qwen2.5-1.5b | E_V: `ggml:f16:q4_0` | +0.28 [+0.14, +0.46] | +0.61 [+0.44, +0.78] | +0.32 [+0.08, +0.56] | no_collapse | arm P passed | tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); Kaggle CPU: Intel(R) Xeon(R) CPU @ 2.20GHz |
| qwen2.5-1.5b | E_KV: `ggml:q4_0:q4_0` | +165.61 [+156.86, +174.11] | +174.98 [+167.49, +182.73] | +9.37 [+0.13, +18.03] | collapse | arm P passed | tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); Kaggle CPU: Intel(R) Xeon(R) CPU @ 2.20GHz |
| qwen2.5-1.5b | E_8: `ggml:q8_0:q8_0` | -0.02 [-0.11, +0.08] | +0.34 [+0.21, +0.46] | +0.35 [+0.19, +0.51] | no_collapse | arm P passed | tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); Kaggle CPU: Intel(R) Xeon(R) CPU @ 2.20GHz |
| qwen2.5-1.5b | E_K8: `ggml:q8_0:f16` | -0.00 [-0.10, +0.09] | +0.34 [+0.21, +0.46] | +0.34 [+0.18, +0.50] | no_collapse | arm P passed | tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); Kaggle CPU: Intel(R) Xeon(R) CPU @ 2.20GHz |
| qwen2.5-1.5b | F: `cmp:uint4:f16` | +106.07 [+99.94, +112.48] | +119.43 [+113.36, +126.15] | +13.36 [+5.86, +21.15] | collapse | arm P passed (validates the q4_0 primitive; no engine twin of this scheme) | tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); Kaggle CPU: Intel(R) Xeon(R) CPU @ 2.20GHz |
| qwen2.5-1.5b | B_h: `ggml:q4_0:f16:hada` | +139.34 [+130.43, +148.04] | +179.45 [+172.66, +186.16] | +40.12 [+29.09, +50.39] | collapse | arm H passed | tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); Kaggle CPU: AMD EPYC 7B12 |
| qwen2.5-1.5b | E_V_h: `ggml:f16:q4_0:hada` | +0.08 [-0.02, +0.18] | +0.33 [+0.17, +0.51] | +0.26 [+0.07, +0.44] | no_collapse | arm H passed | tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); Kaggle CPU: AMD EPYC 7B12 |
| qwen2.5-1.5b | E_KV_h: `ggml:q4_0:q4_0:hada` | +140.97 [+131.75, +149.96] | +180.33 [+173.84, +186.77] | +39.36 [+28.39, +49.89] | collapse | arm H passed | tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); Kaggle CPU: AMD EPYC 7B12 |
| qwen2.5-1.5b | E_8_h: `ggml:q8_0:q8_0:hada` | +0.03 [-0.06, +0.11] | +0.34 [+0.21, +0.47] | +0.31 [+0.15, +0.48] | no_collapse | arm H passed | tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); Kaggle CPU: AMD EPYC 7B12 |
| qwen2.5-1.5b | E_K8_h: `ggml:q8_0:f16:hada` | +0.03 [-0.06, +0.11] | +0.34 [+0.21, +0.48] | +0.31 [+0.14, +0.49] | no_collapse | arm H passed | tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); Kaggle CPU: AMD EPYC 7B12 |
| eurollm-1.7b | A: `ggml:q4_0:f16:norm` | +1.12 [+0.85, +1.37] | +1.59 [+1.24, +1.94] | +0.48 [+0.05, +0.90] | no_collapse | arm P passed | tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); laptop CPU: 12th Gen Intel(R) Core(TM) i3-1215U |
| eurollm-1.7b | B: `ggml:q4_0:f16:rot` | +0.25 [+0.11, +0.39] | +0.44 [+0.26, +0.61] | +0.19 [-0.04, +0.41] | no_collapse | simulator only (randomized rotation of S3, no engine counterpart) | tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); laptop CPU: 12th Gen Intel(R) Core(TM) i3-1215U |
| eurollm-1.7b | C_S2: `KV8:S2` | +62.46 [+58.02, +66.99] | +109.68 [+102.89, +116.60] | +47.22 [+40.47, +53.98] | collapse | simulator only (ternary K quantizer S2, no engine counterpart) | tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); laptop CPU: 12th Gen Intel(R) Core(TM) i3-1215U |
| eurollm-1.7b | C_S3: `KV8:S3` | +15.89 [+14.27, +17.60] | +31.65 [+29.12, +34.24] | +15.76 [+13.34, +18.26] | collapse | simulator only (randomized rotation of S3, no engine counterpart) | tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); laptop CPU: 12th Gen Intel(R) Core(TM) i3-1215U |
| eurollm-1.7b | D: `ggml:q4_0:f16:prerope:norm` | +0.97 [+0.64, +1.27] | +1.80 [+1.48, +2.12] | +0.83 [+0.45, +1.20] | no_collapse | arm P passed (validates the q4_0 primitive; no engine twin of this scheme) | tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); laptop CPU: 12th Gen Intel(R) Core(TM) i3-1215U |
| eurollm-1.7b | E_V: `ggml:f16:q4_0` | +0.14 [+0.07, +0.21] | +0.13 [+0.02, +0.25] | -0.02 [-0.14, +0.12] | no_collapse | arm P passed | tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); laptop CPU: 12th Gen Intel(R) Core(TM) i3-1215U |
| eurollm-1.7b | E_KV: `ggml:q4_0:q4_0:norm` | +1.40 [+1.17, +1.63] | +2.12 [+1.79, +2.43] | +0.72 [+0.27, +1.14] | no_collapse | arm P passed | tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); laptop CPU: 12th Gen Intel(R) Core(TM) i3-1215U |
| eurollm-1.7b | E_8: `ggml:q8_0:q8_0:norm` | -0.00 [-0.02, +0.02] | -0.01 [-0.04, +0.01] | -0.01 [-0.04, +0.02] | no_collapse | arm P passed | tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); laptop CPU: 12th Gen Intel(R) Core(TM) i3-1215U |
| eurollm-1.7b | E_K8: `ggml:q8_0:f16:norm` | +0.01 [-0.00, +0.03] | -0.01 [-0.02, +0.01] | -0.02 [-0.04, +0.00] | no_collapse | arm P passed | tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); laptop CPU: 12th Gen Intel(R) Core(TM) i3-1215U |
| eurollm-1.7b | F: `cmp:uint4:f16:norm` | +0.79 [+0.61, +0.98] | +0.82 [+0.51, +1.11] | +0.02 [-0.34, +0.37] | no_collapse | arm P passed (validates the q4_0 primitive; no engine twin of this scheme) | tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); laptop CPU: 12th Gen Intel(R) Core(TM) i3-1215U |
| eurollm-1.7b | B_h: `ggml:q4_0:f16:hada:norm` | +0.25 [+0.08, +0.43] | +0.54 [+0.36, +0.72] | +0.28 [+0.07, +0.50] | no_collapse | arm H passed | tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); laptop CPU: 12th Gen Intel(R) Core(TM) i3-1215U |
| eurollm-1.7b | E_V_h: `ggml:f16:q4_0:hada` | +0.00 [-0.08, +0.08] | -0.06 [-0.15, +0.03] | -0.07 [-0.19, +0.06] | no_collapse | arm H passed | tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); laptop CPU: 12th Gen Intel(R) Core(TM) i3-1215U |
| eurollm-1.7b | E_KV_h: `ggml:q4_0:q4_0:hada:norm` | +0.29 [+0.12, +0.46] | +0.31 [+0.13, +0.49] | +0.02 [-0.24, +0.26] | no_collapse | arm H passed | tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); laptop CPU: 12th Gen Intel(R) Core(TM) i3-1215U |
| eurollm-1.7b | E_8_h: `ggml:q8_0:q8_0:hada:norm` | -0.01 [-0.02, -0.00] | -0.01 [-0.02, -0.00] | -0.00 [-0.01, +0.01] | no_collapse | arm H passed | tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); laptop CPU: 12th Gen Intel(R) Core(TM) i3-1215U |
| eurollm-1.7b | E_K8_h: `ggml:q8_0:f16:hada:norm` | +0.00 [-0.01, +0.01] | -0.00 [-0.01, +0.00] | -0.01 [-0.02, +0.01] | no_collapse | arm H passed | tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); laptop CPU: 12th Gen Intel(R) Core(TM) i3-1215U |

**Що показують абляції (описово; механізм не встановлено).**
- **Qwen2.5-1.5B.** Колапс (нижня межа ІД `rel_EN` > +10 п.п.) мають **усі** 4-бітні й коротші схеми K: `q4_0` без обертання (+165.5 % EN / +174.8 % UK), з обертанням рушія (+139.3 / +179.5), з обертанням S3 (+151.9 / +183.1), до RoPE (+167.7 / +177.4), INT4 min-max (+106.1 / +119.4), тернарні S2 (+166 / +207) і S3 (+224 / +272).
  **Не** мають: `q8_0` на K (≤ +0.34 п.п.) і 4-бітний V (+0.28 / +0.61 без обертання, +0.08 / +0.33 з обертанням рушія). Обертання рушія стискає EN-шкоду до 0.84× і лишає UK (1.03×).
- **Qwen2.5-0.5B (лише симулятор, «W1 not run»).** Те саме якісно, але шкода менша на EN і сильніше розходиться за мовами: `q4_0` без обертання +42.4 / +70.5, з обертанням рушія +46.7 / +122.5 (EN 1.10×, UK 1.74×; R +28.1 → +75.8 п.п.), до RoPE +33.4 / +73.1, INT4 +50.8 / +110.1; V 4-бітний і K 8-бітний — без колапсу (K `q8_0`: +0.87 / +2.71 без обертання — найбільший 8-бітний ефект у таблиці; ІД EN [+0.56, +1.20]).
- **EuroLLM-1.7B (порядок каналів кешу).** `q4_0` на K без обертання +1.12 / +1.59 (немає колапсу), з обертанням рушія +0.25 / +0.54, S3 +0.25 / +0.44, до RoPE +0.97 / +1.80, INT4 +0.79 / +0.82; 8 біт ≈ 0. Тернарні S2 і S3 **колапсують** (+62.5 / +109.7 і +15.9 / +31.7): колапс тернарного K не специфічний для Qwen (для 4-бітних `q4_0`/INT4 EuroLLM не колапсує).
- **Форма сітки (F).** INT4 min-max проти `q4_0`: Qwen2.5-1.5B +106 проти +166 (EN), Qwen2.5-0.5B +51 проти +42, EuroLLM +0.79 проти +1.12; тобто сітка змінює розмір шкоди, але не знімає колапс.

### 4.3 Двигун: обертання ввімкнене (T53) і вимкнене (`LLAMA_ATTN_ROT_DISABLE=1`) — один рушій, один пристрій (ноут CPU), ті самі ваги Q8_0 і вікна

Відношення off/on показане лише там, де `rel_EN(on)` ≥ 0.5 п.п. (нижче — шум). Бази `f16/f16` обох наборів ідентичні по кожному токену.

| модель | K/V | rel EN, % (on → off) | rel UK, % (on → off) | R, п.п. (on → off) | off/on, EN | off/on, UK | рушій; бекенд; ваги; режим; пристрій (обидва набори; off — з `LLAMA_ATTN_ROT_DISABLE=1`) |
|---|---|---|---|---|---|---|---|
| qwen2.5-1.5b (`qwen2.5-1.5b.cpu.q8_0`) | q4_0/f16 | +138.07 [+129.38, +146.60] → +165.60 [+156.91, +174.13] | +178.81 → +174.50 | +40.74 → +8.90 | 1.20 | 0.98 | llama.cpp 7b923e6, FA=1; cpu; ваги Q8_0; engine fp32 activations; CPU: 12th Gen Intel(R) Core(TM) i3-1215U |
| qwen2.5-1.5b (`qwen2.5-1.5b.cpu.q8_0`) | f16/q4_0 | -0.00 [-0.11, +0.10] → +0.13 [-0.03, +0.29] | +0.22 → +0.49 | +0.22 → +0.37 | — | — | llama.cpp 7b923e6, FA=1; cpu; ваги Q8_0; engine fp32 activations; CPU: 12th Gen Intel(R) Core(TM) i3-1215U |
| qwen2.5-1.5b (`qwen2.5-1.5b.cpu.q8_0`) | q4_0/q4_0 | +138.95 [+130.22, +147.54] → +165.32 [+156.73, +173.75] | +178.53 → +174.77 | +39.58 → +9.45 | 1.19 | 0.98 | llama.cpp 7b923e6, FA=1; cpu; ваги Q8_0; engine fp32 activations; CPU: 12th Gen Intel(R) Core(TM) i3-1215U |
| qwen2.5-1.5b (`qwen2.5-1.5b.cpu.q8_0`) | q8_0/q8_0 | +0.03 [-0.06, +0.13] → -0.02 [-0.12, +0.08] | +0.27 → +0.32 | +0.24 → +0.34 | — | — | llama.cpp 7b923e6, FA=1; cpu; ваги Q8_0; engine fp32 activations; CPU: 12th Gen Intel(R) Core(TM) i3-1215U |
| eurollm-1.7b (`eurollm-1.7b.cpu.q8_0`) | q4_0/f16 | +0.26 [+0.08, +0.45] → +1.18 [+0.91, +1.43] | +0.41 → +1.79 | +0.15 → +0.61 | — | — | llama.cpp 7b923e6, FA=1; cpu; ваги Q8_0; engine fp32 activations; CPU: 12th Gen Intel(R) Core(TM) i3-1215U |
| eurollm-1.7b (`eurollm-1.7b.cpu.q8_0`) | f16/q4_0 | -0.04 [-0.16, +0.08] → +0.31 [+0.19, +0.42] | -0.11 → +0.15 | -0.07 → -0.16 | — | — | llama.cpp 7b923e6, FA=1; cpu; ваги Q8_0; engine fp32 activations; CPU: 12th Gen Intel(R) Core(TM) i3-1215U |
| eurollm-1.7b (`eurollm-1.7b.cpu.q8_0`) | q4_0/q4_0 | +0.25 [+0.11, +0.40] → +1.55 [+1.30, +1.80] | +0.31 → +2.00 | +0.06 → +0.45 | — | — | llama.cpp 7b923e6, FA=1; cpu; ваги Q8_0; engine fp32 activations; CPU: 12th Gen Intel(R) Core(TM) i3-1215U |
| eurollm-1.7b (`eurollm-1.7b.cpu.q8_0`) | q8_0/q8_0 | +0.02 [-0.03, +0.08] → -0.00 [-0.05, +0.05] | +0.06 → +0.01 | +0.04 → +0.01 | — | — | llama.cpp 7b923e6, FA=1; cpu; ваги Q8_0; engine fp32 activations; CPU: 12th Gen Intel(R) Core(TM) i3-1215U |

Збіг бази `f16/f16` (без квантизованого кешу) між наборами on і off: qwen2.5-1.5b: EN max |ΔNLL вікна| = 0, lp ідентичні = True, UK max |ΔNLL вікна| = 0, lp ідентичні = True; eurollm-1.7b: EN max |ΔNLL вікна| = 0, lp ідентичні = True, UK max |ΔNLL вікна| = 0, lp ідентичні = True

**Читання (описово; у таблиці порядок «on → off», у цьому абзаці — дія вмикання обертання: вимкнене → ввімкнене).** У EuroLLM вмикання обертання зменшує шкоду `q4_0` на K у 4.4–6.5 разів (EN `q4_0/f16` +1.18 → +0.26 %, UK +1.79 → +0.41 %; `q4_0/q4_0` EN +1.55 → +0.25 %), ІД не перекриваються. У Qwen2.5-1.5B обертання **не знімає** колапс: EN +165.6 → +138.1 % (у 1.20 разів менше), UK +174.5 → +178.8 % (на 2 % більше, у межах шуму колапсного режиму); через це **R зростає** з обертанням (+8.9 → +40.7 п.п. для `q4_0/f16`): обертання допомагає EN, але не UK. Це спостереження двигуна, воно збігається із симуляторним (`B_h`/`A`: EN 0.84×, UK 1.03×).

### 4.4 Правила M1–M3

- **M1 (колапс Qwen знімається обертанням) — СПРОСТОВАНО.** *Прямо двигуном, незалежно від спроби 2:* рядки T53 з обертанням колапсують (Qwen2.5-1.5B EN `q4_0/f16`: +138.1 % Q8_0, +139.3 % F16), і двигун із вимкненим обертанням теж (+165.6 %, §4.3); обертання колапс не знімає. *Симулятор* (входи, що спираються на B-A3): правило з PLAN §6: підтверджено, якщо A колапсує, а B ні; спростовано, якщо B колапсує. B (рандомізоване обертання S3) колапсує в Qwen2.5-1.5B (+151.9 / +183.1 %) і в Qwen2.5-0.5B (+49.8 / +125.8 %). `rel_EN(B)/rel_EN(A)` = 0.92 (1.5B), 1.17 (0.5B); `rel_EN(S3)/rel_EN(S2)` = 1.35 (1.5B), 0.98 (0.5B).
  **M1h** (поправка B-A3: те саме правило з `B′` = обертання рушія) — **СПРОСТОВАНО** в обох (1.5B: +139.3 / +179.5; відношення EN 0.84×, UK 1.03×; 0.5B: +46.7 / +122.5; EN 1.10×, UK 1.74×). Для 1.5B двигунний рядок із обертанням (T53: +139.3 %) це спростування давав ще до цього моста (§7, п. 9, B-A3 п. 5). **Нічого не стверджується поза двома моделями й цими двома обертаннями.**
- **M2 (колапс специфічний для Qwen серед виміряних моделей) — СПРОСТОВАНО (з допущеними рядками survey; офіційний вердикт за B-A2); без рядків survey — ПІДТВЕРДЖЕНО.** Рядки: двигун T53 з V2 пройденим (Qwen2.5-1.5B Q8_0 і F16 — колапс; EuroLLM, Gemma-2-9B-IT, MamayLM, BgGPT — ні), симулятор `B′` для моделей з пройденим плечем H (Qwen2.5-1.5B — колапс; EuroLLM — ні; рядок A без обертання — окремо, поза вердиктом),
  і допущені рядки survey (14: коміт гілки `8a9c1c36`; критерій допуску — B-A2; їхній V2-lite слабший за V2 T53; пристрій: CUDA T4 для 12 рядків, Kaggle CPU для двох рядків Spectra 1.5B). Єдині рядки з назвою Qwen у survey — **Qwen3-8B-Base** (`q4_0/f16`: EN +0.67 %, UK +2.99 %; його варіант `-nobos`: +0.56 %, +1.56 %) — **не колапсують**, звідки спростування;
  жоден не-Qwen рядок не колапсує. Опис, що випливає (без причини): колапс виміряно в **Qwen2.5**, а не в родині Qwen. Рядки Qwen2.5-7B T53 (V2 не пройдено, статус не змінено) у M2 не входять; їхній колапс на CPU і CUDA описано в §1.
- **M3 (описово, без вердикту, не причинно).** За **103** рядками (двигун T53, двигун без обертання, симулятор, survey) Spearman між `rel_EN` і `R` = **0.78** [0.66, 0.85] (bootstrap за рядками). Малюнок: `fig_bridge_R_vs_rel_en.{png,pdf}` (вісь x симлог, смуги — ІД `R`). Рядки однієї моделі залежні; варіація шкоди між конфігураціями — це дизайн, а не експеримент про шкоду; жодного речення про «шкода породжує нерівність».

### Рядки M2

| модель | роль | конфігурація | набір | rel EN, % | rel UK, % | статус | рушій; бекенд; ваги; режим; пристрій |
|---|---|---|---|---|---|---|---|
| qwen2.5-1.5b | engine | q4_0/f16 | `qwen2.5-1.5b.cpu.q8_0` | +138.07 | +178.81 | collapse | llama.cpp 7b923e6, FA=1; cpu; ваги Q8_0; engine fp32 activations; CPU: 12th Gen Intel(R) Core(TM) i3-1215U |
| qwen2.5-1.5b | engine | q4_0/f16 | `qwen2.5-1.5b.cpu.f16` | +139.28 | +179.40 | collapse | llama.cpp 7b923e6, FA=1; cpu; ваги F16; engine fp32 activations; CPU: Intel(R) Xeon(R) CPU @ 2.20GHz |
| eurollm-1.7b | engine | q4_0/f16 | `eurollm-1.7b.cpu.q8_0` | +0.26 | +0.41 | no_collapse | llama.cpp 7b923e6, FA=1; cpu; ваги Q8_0; engine fp32 activations; CPU: 12th Gen Intel(R) Core(TM) i3-1215U |
| gemma-2-9b-it | engine | q4_0/f16 | `gemma-2-9b-it.cuda.q8_0` | +0.04 | +0.05 | no_collapse | llama.cpp 7b923e6, FA=1; cuda; ваги Q8_0; engine fp32 activations; CUDA0 (ngl 999); host Intel(R) Xeon(R) CPU @ 2.00GHz |
| mamaylm-gemma-2-9b-it-v0.1 | engine | q4_0/f16 | `mamaylm-gemma-2-9b-it-v0.1.cuda.q8_0` | -0.04 | +0.13 | no_collapse | llama.cpp 7b923e6, FA=1; cuda; ваги Q8_0; engine fp32 activations; CUDA0 (ngl 999); host Intel(R) Xeon(R) CPU @ 2.00GHz |
| bggpt-gemma-2-9b-it-v1.0 | engine | q4_0/f16 | `bggpt-gemma-2-9b-it-v1.0.cuda.q8_0` | -0.01 | +0.01 | no_collapse | llama.cpp 7b923e6, FA=1; cuda; ваги Q8_0; engine fp32 activations; CUDA0 (ngl 999); host Intel(R) Xeon(R) CPU @ 2.00GHz |
| qwen2.5-1.5b | simulator | ggml:q4_0:f16:hada | `qwen2.5-1.5b.cpu.legacy32.hada` | +139.34 | +179.45 | collapse | tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); Kaggle CPU: AMD EPYC 7B12 |
| eurollm-1.7b | simulator | ggml:q4_0:f16:hada | `eurollm-1.7b.cpu.legacy32.hada` | +0.25 | +0.54 | no_collapse | tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); laptop CPU: 12th Gen Intel(R) Core(TM) i3-1215U |
| eurollm-9b-instruct | survey | q4_0/f16 | `eurollm-9b-instruct.cuda.q8_0` | +0.12 | +0.20 | no_collapse | llama.cpp 7b923e6, FA=1; cuda; ваги Q8_0; engine fp32 activations; CUDA0 (ngl 999); host Intel(R) Xeon(R) CPU @ 2.00GHz |
| gemma-3-12b-it | survey | q4_0/f16 | `gemma-3-12b-it.cuda.q8_0` | -0.38 | -0.43 | no_collapse | llama.cpp 7b923e6, FA=1; cuda; ваги Q8_0; engine fp32 activations; CUDA0 (ngl 999); host Intel(R) Xeon(R) CPU @ 2.00GHz |
| llama-3.1-8b | survey | q4_0/f16 | `llama-3.1-8b.cuda.q8_0` | +0.19 | +0.51 | no_collapse | llama.cpp 7b923e6, FA=1; cuda; ваги Q8_0; engine fp32 activations; CUDA0 (ngl 999); host Intel(R) Xeon(R) CPU @ 2.00GHz |
| mamaylm-gemma-3-12b-it-v1.0 | survey | q4_0/f16 | `mamaylm-gemma-3-12b-it-v1.0.cuda.q8_0` | -0.08 | +0.29 | no_collapse | llama.cpp 7b923e6, FA=1; cuda; ваги Q8_0; engine fp32 activations; CUDA0 (ngl 999); host Intel(R) Xeon(R) CPU @ 2.00GHz |
| mistral-7b-v0.3 | survey | q4_0/f16 | `mistral-7b-v0.3.cuda.q8_0` | +0.09 | +0.35 | no_collapse | llama.cpp 7b923e6, FA=1; cuda; ваги Q8_0; engine fp32 activations; CUDA0 (ngl 999); host Intel(R) Xeon(R) CPU @ 2.00GHz |
| olmo-2-1124-7b | survey | q4_0/f16 | `olmo-2-1124-7b.cuda.q8_0` | +0.07 | +0.13 | no_collapse | llama.cpp 7b923e6, FA=1; cuda; ваги Q8_0; engine fp32 activations; CUDA0 (ngl 999); host Intel(R) Xeon(R) CPU @ 2.00GHz |
| qwen3-8b-base-nobos | survey | q4_0/f16 | `qwen3-8b-base-nobos.cuda.q8_0` | +0.56 | +1.56 | no_collapse | llama.cpp 7b923e6, FA=1; cuda; ваги Q8_0; engine fp32 activations; CUDA0 (ngl 999); host Intel(R) Xeon(R) CPU @ 2.00GHz |
| qwen3-8b-base | survey | q4_0/f16 | `qwen3-8b-base.cuda.q8_0` | +0.67 | +2.99 | no_collapse | llama.cpp 7b923e6, FA=1; cuda; ваги Q8_0; engine fp32 activations; CUDA0 (ngl 999); host Intel(R) Xeon(R) CPU @ 2.00GHz |
| spectra-floatlm-1.5b | survey | q4_0/f16 | `spectra-floatlm-1.5b.cpu-avx2-kaggle.q8_0` | +0.13 | +0.58 | no_collapse | llama.cpp 7b923e6, FA=1; cpu-avx2-kaggle; ваги Q8_0; engine fp32 activations; CPU: Intel(R) Xeon(R) CPU @ 2.20GHz |
| spectra-floatlm-1.5b | survey | q4_0/f16 | `spectra-floatlm-1.5b.cuda.q8_0` | +0.19 | +0.67 | no_collapse | llama.cpp 7b923e6, FA=1; cuda; ваги Q8_0; engine fp32 activations; CUDA0 (ngl 999); host Intel(R) Xeon(R) CPU @ 2.00GHz |
| spectra-floatlm-2.4b | survey | q4_0/f16 | `spectra-floatlm-2.4b.cuda.q8_0` | +0.15 | +0.52 | no_collapse | llama.cpp 7b923e6, FA=1; cuda; ваги Q8_0; engine fp32 activations; CUDA0 (ngl 999); host Intel(R) Xeon(R) CPU @ 2.00GHz |
| spectra-trilm-1.5b | survey | q4_0/f16 | `spectra-trilm-1.5b.cpu-avx2-kaggle.q8_0` | +0.06 | +0.13 | no_collapse | llama.cpp 7b923e6, FA=1; cpu-avx2-kaggle; ваги Q8_0; engine fp32 activations; CPU: Intel(R) Xeon(R) CPU @ 2.20GHz |
| spectra-trilm-1.5b | survey | q4_0/f16 | `spectra-trilm-1.5b.cuda.q8_0` | +0.06 | +0.07 | no_collapse | llama.cpp 7b923e6, FA=1; cuda; ваги Q8_0; engine fp32 activations; CUDA0 (ngl 999); host Intel(R) Xeon(R) CPU @ 2.00GHz |
| spectra-trilm-2.4b | survey | q4_0/f16 | `spectra-trilm-2.4b.cuda.q8_0` | +0.08 | +0.11 | no_collapse | llama.cpp 7b923e6, FA=1; cuda; ваги Q8_0; engine fp32 activations; CUDA0 (ngl 999); host Intel(R) Xeon(R) CPU @ 2.00GHz |
| qwen2.5-1.5b | simulator_plain | ggml:q4_0:f16 (no rotation) | `qwen2.5-1.5b.cpu.legacy32` | +165.53 | +174.80 | collapse | tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); Kaggle CPU: Intel(R) Xeon(R) CPU @ 2.20GHz |
| eurollm-1.7b | simulator_plain | ggml:q4_0:f16 (no rotation) | `eurollm-1.7b.cpu.legacy32` | +1.12 | +1.59 | no_collapse | tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); laptop CPU: 12th Gen Intel(R) Core(TM) i3-1215U |

## 5. Діагностики K (описово; жодна не є тестом, жодне правило їх не використовує)

`scripts/ggmlbridge_kstats.py`, `legacy32`, CPU, EN-вікна 0–7 (1489 токенів у Qwen, 1556 в EuroLLM, перший токен кожного вікна входить). Qwen2.5-0.5B і EuroLLM — ноут; Qwen2.5-1.5B — Kaggle CPU (HF-ваги локально немає). K — після RoPE (те, що лежить у кеші), блоки по 32 у порядку каналів кешу (EuroLLM — `--norm`).
Колонки «після обертання» — додатковий вивід поправки B-A4 (написана після того, як рядки абляцій було видно); решта — зафіксовано до даних.

| модель | частка блоків 32 з max/median > 8, середнє по шарах (макс. шару) | те саме після обертання рушія | відносна помилка `q4_0`, K: без → з обертанням | `q4_0`, V: без → з обертанням (n = 64) | `q8_0`, K: без → з | перетин топ-8 каналів `\|bias\|` і `max\|k\|` до RoPE (випадково) | Spearman bias—max\|k\| |
|---|---|---|---|---|---|---|---|
| Qwen2.5-0.5B (голова 64) | 0.323 (1.000) | 0.0020 (0.012) | 0.0124 → 0.0049 | 0.0099 → 0.0073 | 8.1·10⁻⁵ → 1.7·10⁻⁵ | 4.2 (1.0) | 0.42 |
| Qwen2.5-1.5B (голова 128) | 0.229 (0.561) | 0.0016 (0.0029) | 0.0051 → 0.0058 | 0.0094 → 0.0073 | 3.8·10⁻⁵ → 1.8·10⁻⁵ | 4.4 (0.5) | 0.31 |
| EuroLLM-1.7B (голова 128, без `k_proj.bias`) | 0.256 (0.350) | 0.0014 (0.0025) | 0.0161 → 0.0069 | 0.0094 → 0.0073 | 6.4·10⁻⁵ → 2.7·10⁻⁵ | — (немає bias) | — |

**Що це описує.**
1. У K обох Qwen2.5 канали з великим `|k_proj.bias|` збігаються з каналами найбільшого `max|k|` до RoPE значно частіше за випадок (4.2 із 8 проти 1.0 у 0.5B; 4.4 проти 0.5 у 1.5B), у EuroLLM bias немає, а частка «викидних» блоків така сама (0.26). Збіг «bias ↔ викиди» **не** відрізняє Qwen2.5 від EuroLLM за часткою викидних блоків.
2. Обертання рушія розплющує блокову структуру (частка викидних блоків 0.23–0.32 → 0.14–0.20 %). Відносна помилка `q4_0` на K при цьому зменшується в Qwen2.5-0.5B (0.0124 → 0.0049) і EuroLLM (0.0161 → 0.0069) у 2.3–2.5 рази, але в Qwen2.5-1.5B **не зменшується** (0.0051 → 0.0058, на 14 % більше). V (блоки по 64) покращується на 22–26 % в усіх трьох. Знак зміни шкоди не збігається зі знаком зміни помилки: у 1.5B помилка K зростає, а EN-шкода падає (двигун +165.6 → +138.1 %; UK без змін); у 0.5B помилка падає в 2.5 рази, а шкода в симуляторі зростає (EN +42.4 → +46.7 %, UK +70.5 → +122.5 %).
3. Агрегована похибка K не впорядковує шкоду між моделями: `q4_0` без обертання має в Qwen2.5-1.5B **найменшу** з трьох відносну похибку K (0.0051 проти 0.0161 в EuroLLM; з обертанням 0.0058 проти 0.0069), а колапс — лише в Qwen2.5. У 1.5B похибка K менша, ніж у V (0.0094), а 4-бітний V нешкідливий, 4-бітний K — колапсує.
Висновків про механізм з цього не робиться: агрегована фробеніусова похибка не дорівнює похибці, що важить для уваги (канали, токени, шари).

## 6. Що це означає для статті (лише пропозиція; `paper/` не редагувалась)

Для розділу про реальні типи KV-кешу llama.cpp слід називати їх так, як вони працюють у піновому релізі (v1.2.0): `q4_0`/`q8_0` у кеші — це квантизація **з обертанням Адамара за замовчуванням** (K — на всю голову, V — блоками по 64), і наші цифри T53 і survey стосуються цього режиму (що саме перевірено — «Головне», п. 1). Без обертання (`LLAMA_ATTN_ROT_DISABLE=1`)
шкода `q4_0` на K у EuroLLM-1.7B у 4–6 разів більша (EN +1.18 % проти +0.26 %; `q4_0/q4_0` +1.55 % проти +0.25 %), тож твердження «`q4_0` майже нешкідливий поза Qwen» слід прив'язувати до налаштування обертання (ввімкнене за замовчуванням у v1.2.0; з якого релізу — не встановлено) і не переносити на рушії чи збірки без нього.
Симулятор `tenzo.kv` зі схемою `ggml:*:hada` відтворює рушій в обох режимах у зареєстрованому допуску на двох моделях (спроба 1 провалилась — це в звіті, причина знайдена й зафіксована в поправці), включно з колапсом Qwen2.5-1.5B (+139.3 % проти +139.3 % EN); у цих межах його можна використовувати для питання «що змінює шкоду», але не як доказ механізму.

Щодо колапсу K у Qwen2.5: 4-бітний K колапсує за кожної випробуваної сітки й обертання (`q4_0` з обертанням рушія й без, рандомізоване обертання S3, квантизація до RoPE, INT4 min-max, тернарні S2/S3), 8-бітний K і 4-бітний V — ні; гіпотеза M1 «обертання знімає колапс» спростована (в Qwen2.5-1.5B — двигуном
напряму, в 0.5B — лише симулятором); M2 «специфічно для Qwen» — спростована допущеними рядками survey (Qwen3-8B-Base не колапсує; офіційний вердикт за B-A2) і підтверджена лише на рядках T53, тож коректно писати «Qwen2.5», а не «родина Qwen». Обертання зменшує EN-шкоду в Qwen2.5-1.5B (1.20× у двигуні), але не UK, через що розрив R **зростає** (+8.9 → +40.7 п.п.) — описово;
Spearman між `rel_EN` і `R` за 103 рядками 0.78 [0.66, 0.85] — опис дизайну, не причинність. Чому саме Qwen2.5 — цей міст не встановлює; діагностики (§5) показують лише, що агрегована похибка K і частка викидних блоків колапс не пояснюють.

## 7. Decision log

1. **B-A1 (до даних):** EuroLLM-1.7B gated на Hub → її прогони симулятора на CPU ноута (ті самі пристрій і режим, що й її двигунний набір), а не на Kaggle.
2. **B-A2 (до даних; написана після того, як я прочитав P12a survey-агента):** operational-критерій допуску рядків survey у M2 за буквою PLAN §6; V2-lite survey — слабший за T53-V2, це сказано біля кожного рядка; M2 рахується з ними й без них. Також імена схем EuroLLM
   (B без `:norm`), `cmp:uint4:f16:norm`, оцінка пам'яті. Гілка survey за час роботи зсунулась (`fffdeb59` при написанні → `cebe7d8f` у фінальному аналізі, коміт записано в `verdict_bridge.json`); критерій допуску не змінювався.
3. **Спільне ядро W1 і абляцій:** одне ядро на модель із 12 схемами (PLAN §4 «база і всі схеми на одній машині»).
4. **T0 не пройшов з першого разу** (§2); виправлення до будь-яких даних моделей.
5. **Гачки git:** у репозиторії немає активних гачків (`core.hooksPath` не задано, у `hooks/` лише `*.sample`); атрибуції в комітах немає.
6. **`.venv` воркдерева** підключає site-packages основного дерева лише на читання (`zz_main_venv_readonly.pth`). Усі запуски моделей — з `PYTHONDONTWRITEBYTECODE=1`; **два виклики python були без нього** (`-m tenzo.kv.cli --help` і одноразовий скрипт `posthoc_rot.py`, обидва без завантаження моделі). **Перевірка основного дерева наприкінці:** жодного файлу поза `.git`, зміненого після (перший коміт T54 − 3 год); жодного нового `__pycache__` в його `.venv`; його reflog має лише записи Pi-агента (`agent2/2026-12-19-pi-llamacpp`: 00:48:31, 02:06:01, 02:06:52, 05:26:38 EET), жодної моєї дії. У основному дереві я виконував лише читання (`git status/log/reflog/branch`, `find`), `checkout` там не робив; нічого не видалено.
7. **W1, спроба 1, провалилась в обох моделях** (чесно, як і було зареєстровано): EuroLLM — 4 з 8 клітинок поза τ (`w1_attempts/attempt1_eurollm.json`, коміт `284e097`), Qwen2.5-1.5B — 2 з 8 клітинок первинного набору (EN `q4_0/f16` і `q4_0/q4_0`: δ = +0.104 і +0.096 при τ = 0.02;
   UK у межах), стільки ж у вторинному. Скоуп, зареєстрований у PLAN, на цьому зупиняв міст (лише діагностики).
8. **Описова діагностика після провалу (не спроба W1):** чи пояснює розбіжність порядок блоків (`diag/w1_eurollm_layout_diag.json`). Ні: ні HF-послідовні, ні блоки кешу не відтворюють двигун (двигун +0.297 %, симулятор +0.500 % і +0.715 % на EN-вікнах 0–7).
9. **Знахідка обертання й поправка B-A3.** Прочитавши код піна на пошуки «що ще відбувається між проєкцією K і кешем», знайшов обертання за замовчуванням (§2). До написання поправки я **бачив**: (а) двигунну перевірку на двох вікнах EuroLLM; (б) що вже наявний рядок EuroLLM `ggml:q4_0:f16:rot` (рандомізований S3-Адамар, без `norm`) дає
   +0.246 % / +0.436 % при двигуні +0.258 % / +0.407 %. **Тому прохід EuroLLM у спробі 2 — не незалежне підтвердження ідеї.** Qwen2.5-1.5B-скорів симулятора я на той момент не завантажував і не читав (ядро щойно завершувалося; його вихід прочитано лише після пушу B-A3) — **його прохід — перший незалежний тест.**
   У B-A3 до даних зафіксовано: схему `hada`, тест T0b, ті самі τ, правило проходження (плече H, обидві моделі), що спроба 2 — остання (без подальших змін симулятора), ярлики воріт для абляційних рядків, нові запуски двигуна без обертання, M1h і зміну рядків M2. Кожна поправка — окремий коміт перед даними, яких вона стосується.
10. **Мітки часу в заголовках B-A3 («~03:45») і B-A4 («04:50») я оцінив, а не прочитав з годинника** — реально 03:24 і 04:41; виправлено окремими приміткаями в `PLAN.md`. Авторитетний порядок — `git log`. Друга помилка в B-A3: `n_rot_k(192)` написано 128, за кодом — 64 (виправлено приміткою до даних; жодна модель не має голови 192).
11. **Ядро `simh-qwen15` потрапило на інший CPU** (AMD EPYC 7B12 проти Xeon) — §3; я не повторював його, бо різниця на два порядки менша за τ, а рядки різних ядер в абляціях позначені.
12. **Qwen2.5-0.5B** — лише симулятор («W1 not run»: у T53 для нього немає даних двигуна); рядки показані й позначені, у вердикти M2 не входять; M1/M1h для 0.5B — окремо.
13. **OLMo-2-1B не запускалась** (ні часу, ні даних двигуна); у B-A3 п. 7 це заявлено до запусків.
14. **Основне дерево, `paper/`, `results/FINAL_STATUS.md`, чужі гілки не чіпано**; `REALKV_REPORT.md` змінено лише додаванням §11 (B0), решта розділів і `v2_status.json` без змін. Знахідка про обертання **не внесена** в текст T53 — це рішення власника (§9).

15. **M3 і рядки двигуна без обертання.** У 103 рядки M3 увійшли 8 рядків набору `LLAMA_ATTN_ROT_DISABLE=1`; B-A3 п. 6 розширював M3 лише рядками `hada`, тож це **незареєстроване описове доповнення**. Без цих 8 рядків: Spearman 0.786 [0.676, 0.855] (з ними 0.777 [0.662, 0.847]; у тексті §4.4 округлено до 0.78).
16. **Kaggle-сесії.** Перед пушем ядер `simh-qwen05`, `simh-qwen15` і `kstats-h` я перевіряв статус лише **своїх** ядер, а не кількість зайнятих сесій усього акаунта, як вимагали правила (акаунт спільний із survey-агентом). Відкотити це не можна; проблем не помічено (усі три ядра завершились), чужих ядер я не чіпав.
17. **Мітки воріт для рядків без двійника в двигуні.** За B-A3 п. 4 рядки D (`prerope`) і F (`cmp`) несуть результат плеча P, хоча самі схеми двигуна не мають; у позначці це дописано. `KV8:S2` (як і B, `KV8:S3`) — «simulator only».

## 8. Що не можна заявляти

- Нічого про **механізм** колапсу K у Qwen2.5. W1 пройдено — симулятор відтворює рушій у виміряних клітинках, — але абляції показують лише, що *не* знімає колапс (§4): обертання Адамара, перенесення квантизації до RoPE, інша сітка 4 біт. Діагностики §5 описові.
- Що обертання «лікує» чи «не лікує» колапс **взагалі**: виміряно два Qwen2.5 (1.5B, 0.5B) і два типи обертання (S3 і Адамар рушія); у EuroLLM обертання зменшує шкоду q4_0 на K у 4–6 разів (двигун), у Qwen2.5-1.5B — ні.
- Що колапс «специфічний для Qwen» як родини: у survey Qwen3-8B-Base (`q4_0/f16`, V2-lite пройдено) не колапсує; виміряно лише Qwen2.5.
- Що рядки Qwen2.5-7B «пройшли V2» (статус не змінено, рішення власника); що симулятор відтворює CUDA-ядра (відтворюється лише шлях CPU tiled FA, `PLAN.md` §1); що висновки переносяться на генерацію токен за токеном (шлях `one_chunk` квантизує Q; тут міряється лише teacher-forced NLL на префілі).
- Що шкода спричиняє нерівність мов (M3 — лише опис; рядки однієї моделі залежні; варіація шкоди між конфігураціями — це дизайн, а не експеримент).
- Що знахідка про обертання діє в інших версіях llama.cpp: перевірено лише пін `7b923e6` (v1.2.0, 16.12.2026). З якого релізу обертання за замовчуванням — **не встановлено** (клон `~/tenzo-refs/llama.cpp` мілкий — одна фіксація; коментар у коді посилається на PR #21038 репозиторію ggml-org/llama.cpp, який я не читав).
- Нічого про задачі (лише teacher-forced NLL на вікнах FLORES); жодних висловлювань по окремих вікнах при грубій квантизації.

## 9. Запитання власнику

1. Чи рахувати рядки Qwen2.5-7B (CUDA) результатами (рекомендація: так, з позначкою «V2 за A4 (постфактум), V4 пройдено», поза заголовковими підрахунками; §11.6 `REALKV_REPORT.md`). Статус не змінено.
2. **Обертання рушія й T53.** `REALKV_REPORT.md` (розділ про те, що таке квантований K у рушії) і `PLAN.md` §1 цього мосту пишуть, що квантизація — лише округлення значень; це неповно (§2). Я `REALKV_REPORT.md` у цій частині **не правив** (поза завданням). Чи додати до нього примітку-erratum і чи переглянути формулювання статті
   про «реальні типи кешу»?
3. **Моделі T53 без перевірки «обертання вимкнене».** Для Gemma-2-9B-IT, MamayLM, BgGPT, Qwen2.5-7B (CUDA) рядки з `q4_0` зроблено лише з обертанням; EuroLLM показує, що без нього шкода в 4–6 разів більша. Прогін `LLAMA_ATTN_ROT_DISABLE=1` на GPU-ядрі Kaggle (квоту витрачено, тому я не запускав) перевірив би, чи «нешкідливість `q4_0`» Gemma так само залежить від обертання.
4. **Версія рушія.** Знахідку перевірено лише на піні `7b923e6` (v1.2.0). Який реліз заявляти в статті (з якого релізу обертання за замовчуванням — не встановлено; клон мілкий)?
5. **Незалежність плеча H.** Для EuroLLM прохід спроби 2 не є незалежним тестом (§7, п. 9); незалежний — Qwen2.5-1.5B. Чи потрібна третя модель (не-Qwen, голова 128, F16-двигунний набір) для плеча H, і чи запускати OLMo-2-1B, що не встиг?
