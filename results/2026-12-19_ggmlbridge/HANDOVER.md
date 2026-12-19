# T54 — передача роботи (страховка на випадок обриву сесії лімітом)

*Файл оновлюється після кожного завершеного блоку. Час — за годинником ноута (EET). Остання редакція: **19.12 18:59**.*
Читати разом із `PLAN.md` (поправки B-A1…B-A6) і `BRIDGE_REPORT.md` (там — висновки; тут — що робити далі й як перевірити).

## 0. Правила, які діють (від власника; не порушувати)

- Працювати **лише** у worktree `~/CLionProjects/tenzo-kvlib`, гілка `claude/2026-12-19-ggmlbridge`. **Кожну** Bash-команду починати з `cd ~/CLionProjects/tenzo-kvlib &&` (cwd поза worktree «залипає»).
- Не чіпати: основне дерево (`~/CLionProjects/untitled`), `master`, `experimental`, `recovery`, `agent2/*`, `claude/2026-12-19-colab`, `claude/2026-12-20-e13` (лише `git show`), Raspberry Pi, `paper/`, `results/FINAL_STATUS.md`, Kaggle-ядра й файли інших агентів (colab, survey, e13).
- **Коміти без жодної AI-атрибуції** (ні `Co-Authored-By`, ні «Generated with…»). Не комітити: `.claude/`, `CLAUDE.md`, `PROJECT.md`, `ORIGINAL_REQUEST.md`, `TENZO_WORKPLAN*`, `.env` (не читати), файли > 5 МБ, ваги/GGUF, сирий текст FLORES/NTREX/Belebele. У закомічених файлах — без домашніх шляхів (домашній каталог → `~`), IP, імен хостів, токенів.
- Ноут: `MemAvailable ≥ MemoryMax + 2 ГБ`; `systemd-run --user --scope -p MemoryMax=… -p MemorySwapMax=0`; **один важкий процес за раз**; ≥ 5 ГБ вільного диска; батарея < 25 % на батареї → закомітити, оновити звіт, чекати; **нічого не видаляти на ноуті, окрім своїх тимчасових файлів; зупиняти лише свої процеси за PID**.
- Kaggle: перед кожним push дивитись стан **усіх** ядер акаунта; виходи — лише у каталог-скретч поза репозиторієм; **не більше одного GPU-ядра моє водночас**; ліміт акаунта — **2 batch-GPU-сесії, у черзі теж рахуються** (помилка push «Maximum batch GPU session count of 2 reached» = слота немає; чужі ядра не чіпати). Бюджет: пп. 4 + 7 разом ≤ 4 GPU-год (за часом сесії ядра, як у таблиці T53 §6). Токени Kaggle/HF не друкувати й не комітити.
- Передреєстрація: поправка до плану — **окремим комітом, запушеним ДО даних**, яких стосується; поправка після відомого провалу це каже; час брати з `date`.
- `PYTHONDONTWRITEBYTECODE=1`; `.venv/bin/python` для скриптів з numpy/torch, `python3 -I` для решти. Перед «готово» — викликати advisor.
- «Що не можна заявляти»: нічого про механізм; «обертання лікує колапс» поза виміряними моделями/конфігами; жодних причинних тверджень; статус рядків 7B не змінювати поза позначкою власника.

## 1. Завдання власника (19.12 вечір) і стан

| п. | що | стан на 18:15 |
|---|---|---|
| 1 | 7B (CUDA) і якір 7B із C5 — з позначкою «V2 за A4 (постфактум); V4 пройдено; llama.cpp ≈ fp32-подібний еталон до 0.0008», поза заголовковими підрахунками | **зроблено** в erratum E1 (`REALKV_REPORT.md`) і в таблиці пп. у `BRIDGE_REPORT.md`; позначку тримати в таблиці on/off (скрипт ставить її) |
| 2 | Erratum E1 на початку `REALKV_REPORT.md` | **зроблено**, коміт `11835e2` |
| 3 | Реліз: коміт, тег, параметр/прапорець | **зроблено**: `744c0c7310aa…` (#21038, 2026-04-01), тег `b8624`, семантичний `v0.1.0`; публічного параметра й CLI-прапорця немає, є внутрішня `llama_model_set_attn_rot` (`a17e94d229fc…`, `b11596`). `diag/engine_attn_rotation_history.json` + стисло у `BRIDGE_REPORT.md` |
| 4 | Rot off на Gemma-2-9B-IT, MamayLM, BgGPT, Qwen2.5-7B (Kaggle GPU) | **виконано і закомічено** (`9efdd50`): ядро `tenzo-ggmlbridge-rotoff-pair`, 3955 с (**1.10 GPU-год**), `rotoff/`. G1–G3 пройдено (G2 і G3: байт-у-байт із T53; контроль rot on відтворює T53 байт-у-байт — тобто рядки T53 CUDA справді були з обертанням). **G4 повністю підтверджено лише для 7B (8/8) і для перших 5 з 8 конфігурацій Gemma-родини**: журнал ядра обрізався фільтром на 400 рядків (рядки «layer N: dev» з'їли ліміт; виправлено в шаблонах `9efdd50`), тож для `q8_0/q4_0`, `q4_0/q8_0`, `q5_1/q5_1` у Gemma-родини журнального підтвердження немає; непряме: усі квантовані конфігурації відрізняються від T53 байтами, база — ні. P4 використовує саме `q8_0/q4_0` і `q4_0/q8_0`. Варіант добору: повторне невелике ядро (3 конфігурації × 3 моделі, ≈ 0.7 GPU-год) — **не запущено**, вирішити за бюджетом. P1–P5 пораховано (`rotoff/verdict.json`); у звіті ще не описано |
| 5 | OLMo-2-1B, третя модель W1 | поправка B-A5 (+ виправлення `aa2db91`, `n_ctx` = 768). Симулятор і двигун rot on **закомічені**. Двигун rot off — іде (стан у `queue_laptop.log`), далі повтор детермінізму. Попередній перегляд за дорученими даними (скрипт `ggmlbridge_olmo_w1.py`, кінцевий прогін — після rot off): **плече H проходить** (8/8 клітинок у τ = 0.005, max \|δ\| = 0.0038; у клітинках колапсу немає: rel двигуна < 1 %); плече P — після rot off |
| 6 | Таблиця on/off з ІД | скрипт готовий і перевірений на Qwen2.5-1.5B та EuroLLM (збігається з твердженням власника: R on +40.74 → off +8.90 на `q4_0/f16`); решта моделей — коли з'являться дані |
| 7 | Qwen2.5-0.5B (ноут CPU) і Qwen2.5-3B (Kaggle GPU), сітка C плану E13 | поправка B-A6 (`23026a7`) закомічена до даних (хеш плану E13: коміт `142bf18d18b3…`, sha256 файлу `087cb48f…`; `n_kv_head` обох = 2). 0.5B: у черзі ноута після OLMo. 3B: HF fp32-еталон готовий і закомічений; **GPU-ядро `tenzo-ggmlbridge-e13-qwen3b` запушено 18:58 (QUEUED), результатів ще немає**, очікується ≈ 0.5–1 год сесії |
| 8 | Звіт, коміт, push, чистий `git status`, СТОП | після пп. 4–7 (див. §6 цього файлу) |

## 2. Що закомічено, що ні (станом на 18:15)

Закомічено й запушено (гілка `claude/2026-12-19-ggmlbridge`): `PLAN.md` B-A5/B-A6; ids (`ids/`, OLMo і 6 мов Qwen); скрипти `ggmlbridge_rotation_table.py`, `ggmlbridge_olmo_w1.py`, `ggmlbridge_e13_csv.py`, `ggmlbridge_make_ids.py`, `ggmlbridge_laptop_queue.sh` (цей коміт); Kaggle-шаблони й job-файли (`notebooks/kaggle_ggmlbridge_{rotoff,sim,e13}.py`, `notebooks/kaggle_jobs/ggmlbridge_{rotoff_pair,sim_olmo2,hfref_qwen3b,e13_qwen3b}.json`); V1 OLMo (`validation/v1_olmo-2-1b_flores32.json`); симулятор OLMo (`sim/olmo-2-1b.cpu.fp32/`, `sim/kernel_meta_sim_olmo2.json`); HF fp32-еталон 3B (`e13_s/qwen2.5-3b.cuda.q8_0/hfref_fp32/`); erratum E1; історія релізу; таблиця рішень у `BRIDGE_REPORT.md`; **`rotoff/`** (виходи GPU-ядра rot off, контролі, `gates.json`, `verdict.json`, `table_realkv.csv`); `scripts/ggmlbridge_rotoff_gates.py`; `engine_olmo2/olmo-2-1b.cpu.q8_0/` (rot on).

**Не закомічено (лежить у worktree, неповне або ще пишеться):**
- (`engine_olmo2/olmo-2-1b.cpu.q8_0/` — rot on, повне, **закомічено 18:15** окремо: журнал показує `n_rot_k` = 128 для `q4_0` K, 0 для f16 K, 4 рядки `rotation buffer`, жодного `force disabled`.)
- `.../engine_olmo2/olmo-2-1b.cpu.q8_0.norot/` — **іде** (rot off); `.../olmo-2-1b.cpu.q8_0.det/` — ще не почато.
- `e13_s/qwen2.5-0.5b.cpu.q8_0/` та `validation/v1_qwen2.5-0.5b_flores32x8.json` — ще не почато.
- Зміна `scripts/ggmlbridge_e13_csv.py` (читання `run_*.log`) — закомітити з наступним блоком.

## 3. Фонові процеси (мої; зупиняти за PID, якщо більше не потрібні)

- Черга ноута: bash **PID 316549** (`queue_laptop3.sh` зі скретчпаду сесії; журнал `queue_laptop.log` там-таки). Поточний дочірній процес — `llamacpp_score` OLMo rot off. Черга послідовно: OLMo rot off → OLMo детермінізм → (конвертація Qwen2.5-0.5B, якщо GGUF немає) → V1 Qwen 0.5B (8 мов) → HF fp32-еталон 0.5B → сітка C «по конфігураціях» (спершу `main7`, потім `el`; для кожної конфігурації `on`, `off` поспіль) → детермінізм 0.5B.
- Цикл повторів push GPU-ядра **завершено** (PUSHED 17:09:49). Жодних інших моїх циклів немає. Kaggle: `tenzo-ggmlbridge-e13-qwen3b` у черзі/працює (моє єдине GPU-ядро зараз).
- Чужі процеси на ноуті (інша сесія E13 тестує `llamacpp_score` на тому ж CPU) уповільнюють мої прогони; не чіпати.
- **Якщо сесія обірветься, а черга ще йтиме**, вона дописує файли у worktree (не комітить). Продовжувач: подивитись `queue_laptop.log` (там — останні рядки «start/rc») або `ps`; якщо черги вже немає — запустити `scripts/ggmlbridge_laptop_queue.sh` (див. §4.1), який пропускає вже готові блоки.

## 4. Точні команди

### 4.1 Черга ноута
```
cd ~/CLionProjects/tenzo-kvlib && SCRATCH=/шлях/до/скретчу scripts/ggmlbridge_laptop_queue.sh olmo   # лише OLMo (двигун on/off, детермінізм)
cd ~/CLionProjects/tenzo-kvlib && SCRATCH=/шлях/до/скретчу scripts/ggmlbridge_laptop_queue.sh qwen   # лише Qwen2.5-0.5B (V1, HF-еталон, сітка C, детермінізм)
```
`SCRATCH` — каталог поза репозиторієм; в ньому `texts/olmo2_texts.json` і `texts/ggmlbridge_flores8_texts.json` (сирий текст вікон, **не в git**). Відновити: `.venv/bin/python scripts/ggmlbridge_make_ids.py --tokenizer … --bos … --prefix … --texts-out … --meta-out …` (див. `--help`; архів FLORES-200 — `~/tenzo-refs/datasets/flores200/flores200_dataset.tar.gz`, sha256 `b8b0b767…` перевіряється скриптом). Скрипт: GGUF Q8_0 (конвертер піна з `~/tenzo-refs/llama.cpp`, tag `v1.2.0`), бінарник `~/tenzo-refs/llamacpp-build-cpu/llamacpp_score`, **6 потоків**, `systemd-run` зі стелею пам'яті, `guard` чекає на `MemAvailable`. Скрипт **не запускався як файл** (виведений із робочих `queue_laptop.sh`/`queue_laptop3.sh`; `bash -n` пройдено) — якщо його запускати, спершу перевірити, що поточна черга (PID 316549) завершилась, інакше буде два важкі процеси.
- OLMo: `n_ctx` = 768 визначається найдовшим вікном (UK до 607 токенів); у сканері **немає** `--n-ctx`: `n_ctx = ((найдовше_вікно+255)/256)*256`, `n_ubatch = n_ctx`. rot off — змінна середовища `LLAMA_ATTN_ROT_DISABLE=1`.
- Qwen2.5-0.5B: `main7` (en, de, uk, bg, pl, cs, tr) в одному виклику, `n_ctx` 512; `el` (en + el) окремим викликом, `n_ctx` 1280 (усі 32 грецькі вікна > 511 токенів). Конфігурації: `f16/f16`, `q4_0/f16`, `q4_0/q4_0`, `f16/q4_0`, `q8_0/q4_0`, `q8_0/q8_0` (порядок «по конфігураціях» — вибір планування, не зміна плану). Журнали: `run_<K>_<V>.log` у каталозі кожної групи.
- Орієнтир за часом (виміряно на OLMo): EN ≈ 4–5 хв, UK ≈ 12–14 хв **на конфігурацію**; Qwen 0.5B ≈ у 2.5–3 рази швидше на токен, але мов 7; оцінка всієї сітки 0.5B (обидва режими + грецька) — **кілька годин**: якщо часу немає, лишити частину (каталоги пишуться по мірі готовності; таблиця on/off і E13-csv самі позначають відсутні клітинки).

### 4.2 Kaggle: стан, push, вихід
```
cd ~/CLionProjects/tenzo-kvlib && kaggle kernels status catdlia/<slug>          # стан; перевіряти всі ядра акаунта: kaggle kernels list --mine -s tenzo
cd ~/CLionProjects/tenzo-kvlib && PYTHONDONTWRITEBYTECODE=1 python3 scripts/kaggle_push.py notebooks/kaggle_jobs/<job>.json --dir "$SCRATCH/kg_<slug>"   # HEAD має бути на origin; "gpu": false у job = CPU-ядро
cd ~/CLionProjects/tenzo-kvlib && mkdir -p "$SCRATCH/out_<slug>" && kaggle kernels output catdlia/<slug> -p "$SCRATCH/out_<slug>"
```
Ядра: `tenzo-ggmlbridge-rotoff-pair` (GPU, **іде**), `tenzo-ggmlbridge-e13-qwen3b` (GPU, **не запущено**; job `ggmlbridge_e13_qwen3b.json`, таймаут 7200 с, залежить від приватного датасету `catdlia/tenzo-ggmlbridge-texts` — **створено**, 322 КБ, і від `catdlia/tenzo-realkv-build`), `tenzo-ggmlbridge-hfref-qwen3b` і `tenzo-ggmlbridge-sim-olmo2` (CPU, **готові**, виходи вже в репозиторії). Шаблон E13 перевірено лише `--no-push` (синтаксис і підготовка), на Kaggle **ще не виконувався**: перший запуск може виявити помилку — тоді подивитись журнал ядра, виправити шаблон окремим комітом і повторити (бюджет GPU рахується за час сесії навіть невдалої).
**Запуск 3B — лише коли `rotoff-pair` завершено** (за один раз одне моє GPU-ядро) і є слот (чужі ядра `tenzo-survey-norot2` тощо можуть його займати; тоді повторювати push раз на ~4 хв, у цикл під `systemd-run`/nohup, і зупинити цикл за PID після успіху). Якщо слота немає до кінця сесії — у звіті «не запущено: немає GPU-сесії», job-файл уже готовий і закомічений.

### 4.3 Забрати результат ядра `rotoff-pair` і порахувати п. 4
Вихід ядра: `scores/<corpus>/<model>.cuda.q8_0/` (rot off, 8 конфігурацій), `validation/ctrl_rot_on/<corpus>/<model>.cuda.q8_0/` (контроль rot on, `q4_0/q4_0` і `q4_0/f16`, вікна 0–1), `validation/v1_*.json`, `validation/convert_*.log`, `kernel_meta.json` (час, `gguf_sha256`, `hf_sha`, `rotation_env`, аудит GGUF).
```
cd ~/CLionProjects/tenzo-kvlib && D=results/2026-12-19_ggmlbridge/rotoff && mkdir -p $D && cp -r "$SCRATCH/out_rotoff/scores" "$SCRATCH/out_rotoff/validation" $D/ && cp "$SCRATCH/out_rotoff/kernel_meta.json" $D/kernel_meta_rotoff.json
# validation/v2_status.json у $D — файл T53 (results/2026-12-19_realkv/validation/v2_status.json) для тих моделей, у яких G1 і G2 пройдено
cd ~/CLionProjects/tenzo-kvlib && REALKV_RUN_DIR=results/2026-12-19_ggmlbridge/rotoff PYTHONDONTWRITEBYTECODE=1 .venv/bin/python scripts/analyze_realkv.py     # P1–P5 для rot off → $D/verdict.json, table_realkv.csv
cd ~/CLionProjects/tenzo-kvlib && PYTHONDONTWRITEBYTECODE=1 .venv/bin/python scripts/analyze_realkv.py                                                          # той самий скрипт на T53: має відтворити закомічений results/2026-12-19_realkv/verdict.json (перевірка, що скрипт не змінився)
```
Перед підрахунком P1–P5 **перевірити гейти** (PLAN B-A5 п. 3): **G1** — `audit.tensor_signature_sha256` і розміри safetensors у `kernel_meta.json` = `results/2026-12-19_realkv/kernel_meta_pair.json`; **G2** — `f16/f16` база нового ядра проти T53: байт-у-байт або відношення пулового NLL ∈ [0.999, 1.001] і max |ΔNLL вікна| ≤ 0.01; **G3** — контроль rot on проти T53 на вікнах 0–1: те саме; **G4** — у журналах кожного виклику рядків `attention rotation force disabled (LLAMA_ATTN_ROT_DISABLE)` стільки, скільки конфігурацій із квантованим кешем, усі `n_rot_k =`/`n_rot_v =` = 0, жодного `rotation buffer`; у контролях `n_rot_k > 0` і є `rotation buffer`. Журнали у ядрі фільтруються `trim_log` (залишає `rotation|n_rot_[kv]`). Модель, у якої гейт не пройдено, у verdict не входить (написати чому). Вердикти P1–P5 — **окремо для «rot on» (T53) і «rot off»**; 7B — з позначкою власника, поза заголовковими підрахунками.

### 4.4 OLMo-2-1B (W1 і гейти)
```
cd ~/CLionProjects/tenzo-kvlib && PYTHONDONTWRITEBYTECODE=1 .venv/bin/python scripts/ggmlbridge_olmo_w1.py     # → w1_olmo2.json + друк клітинок; ОДНА спроба, результат — яким би не був
```
Скрипт читає `engine_olmo2/olmo-2-1b.cpu.q8_0{,.norot,.det}` і `sim/olmo-2-1b.cpu.fp32`. Плече H = симулятор `:hada` проти двигуна за замовчуванням, плече P = симулятор без обертання проти двигуна з `LLAMA_ATTN_ROT_DISABLE=1`; τ = 0.005 при rel двигуна < 10 %, інакше 0.02; **вирішує плече H**, P — повідомляється (B-A3 п. 4). Гейти в тому ж скрипті: V1, V2-lite (двигун `f16/f16` проти симулятора на вікнах 0–3, відношення ∈ [0.99, 1.01]; PPL EN ∈ [3, 150], UK ∈ [2, 500]), детермінізм (CPU: байт-у-байт), G2 (база on = база off), G4. **Увага:** у скрипті G4 лічить «force disabled» рядки проти кількості виконаних конфігурацій (включно з `f16/f16`); якщо для бази, де кешу квантованого немає, рядка не друкується, — перевірити журнал `…norot/run.log` вручну й, якщо потрібно, виправити лічильник (окремим комітом, до того, як щось писати у звіт).
Після цього додати OLMo-2-1B до таблиці on/off (скрипт `ggmlbridge_rotation_table.py` бере `engine_olmo2/…` автоматично).

### 4.5 Таблиця on/off і E13-рядки
```
cd ~/CLionProjects/tenzo-kvlib && PYTHONDONTWRITEBYTECODE=1 .venv/bin/python scripts/ggmlbridge_rotation_table.py                # → rotation_table.{csv,md,json}; відсутні клітинки перелічено в кінці .md
cd ~/CLionProjects/tenzo-kvlib && PYTHONDONTWRITEBYTECODE=1 .venv/bin/python scripts/ggmlbridge_e13_csv.py --model qwen2.5-0.5b   # → e13_s/e13_rows_qwen2.5-0.5b.csv + gates_qwen2.5-0.5b.json
cd ~/CLionProjects/tenzo-kvlib && PYTHONDONTWRITEBYTECODE=1 .venv/bin/python scripts/ggmlbridge_e13_csv.py --model qwen2.5-3b    # коли дані 3B є
```
Таблиця on/off: один парний bootstrap (`default_rng(0).integers(0, N, (10000, N))`, N = 32 або 48 для flores11), мітки «rot lowers / rot raises / no difference / no harm», патерни «EN only» / «both lowered» (PLAN B-A5 пп. 11–12). Конфігурації беруться як перетин on і off. `ggmlbridge_e13_csv.py` **не запускався на реальних даних Qwen** (їх ще немає) — перший запуск може потребувати виправлень; формат колонок — §6 плану E13 (`origin/claude/2026-12-20-e13:results/2026-12-20_e13/PLAN.md`, читати лише `git show`) + колонка `n_ctx`; V2-lite (a)–(e), V1 по мовах, `bytes_per_token` проти рядків `KV buffer size` у журналах. Єдиний файл `e13_s/e13_rows.csv` (за PLAN B-A6 п. 5) зібрати з двох моделей — скрипт зараз пише по файлу на модель; об'єднати (однаковий заголовок) окремою командою або доробити скрипт.
Дані 3B (коли ядро завершиться): `cp -r "$SCRATCH/out_e13/e13_s/qwen2.5-3b.cuda.q8_0/"{on,off,det} results/2026-12-19_ggmlbridge/e13_s/qwen2.5-3b.cuda.q8_0/` (каталог `hfref_fp32` там уже закомічено) і `validation/v1_qwen2.5-3b_flores32x8.json`; GGUF-аудит і `gguf_sha256` — із `kernel_meta.json` (скрипт очікує `validation/gguf_audit_<model>.json` — створити з `kernel_meta.json`, якщо його немає).

## 5. Що чекає завершення і як перевірити результат

| очікується | ознака готовності | перевірка |
|---|---|---|
| OLMo rot off на ноуті | у `queue_laptop.log` рядок `olmo engine rot=off rc=0`; у `…norot/` 10 файлів `*_{en,uk}.txt` | G4 за журналом; база off = база on |
| OLMo детермінізм | `olmo det rc=0`; у `…det/` 4 файли | байт-у-байт із першими 8 вікнами on-набору (робить `ggmlbridge_olmo_w1.py`) |
| `rotoff-pair` (GPU) | `kaggle kernels status` = COMPLETE; у `kernel_meta.json` `elapsed_s` | G1–G4 (§4.3); час сесії записати в таблицю GPU-годин |
| Qwen2.5-0.5B сітка | рядки `… rc=0` у `queue_laptop.log`; файли `e13_s/qwen2.5-0.5b.cpu.q8_0/{on,off}/{main7,el}/*.txt` | G2/G4 за журналами `run_*.log`; `n_ctx` EN 512 проти 1280 у відношенні ∈ [0.9999, 1.0001] (по всіх 32 вікнах EN через грецький виклик — **відхилення від плану**, записане в B-A6; у звіті вказати) |
| Qwen2.5-3B (GPU) | ядро COMPLETE | як 0.5B + V2-lite (e): HF fp32 3B (`hfref_fp32`) проти бази двигуна, відношення ∈ [0.99, 1.01] |

## 6. Що лишилося зробити (по черзі)

1. Дочекатись OLMo rot off й det → **закомітити** `engine_olmo2/` (з журналами, у яких домашній шлях замінено на `~`) → запустити `ggmlbridge_olmo_w1.py` → закомітити `w1_olmo2.json`.
2. Дочекатись `rotoff-pair` → скопіювати вихід, гейти G1–G4, `analyze_realkv.py` (rot off) → закомітити `rotoff/` → оновити таблицю on/off.
3. Коли `rotoff-pair` завершено й є слот — push `ggmlbridge_e13_qwen3b.json`; GPU-години п. 4 + п. 7 ≤ 4.
4. Сітка 0.5B: `ggmlbridge_e13_csv.py --model qwen2.5-0.5b`; коміт готових груп (повні `main7`/`el` по режимах), неповні не комітити.
5. `rotation_table.{csv,md}` — фінальний прогін, коміт.
6. `BRIDGE_REPORT.md` (укр.): новий розділ про OLMo-2-1B (W1, плечі H/P, гейти, «третя модель»), розділ про rot off для Gemma-родини і 7B (P1–P5 окремо on/off; позначка 7B), таблиця on/off з ІД («числа без перебільшень»: Qwen2.5-1.5B — EN знижується, UK ні; EuroLLM — знижуються обидві; решта — як вийде), рядки E13 з `n_kv_head` обох моделей, таблиця GPU-годин, decision log (провалені push через ліміт сесій і чужі ядра; виправлення припущення «≤ 511 токенів» для OLMo; правило `n_ctx` для грецької; відхилення в перевірці `n_ctx`; порядок конфігурацій «по конфігураціях»), пропозиція формулювання для статті (`paper/` не редагувати), запитання власнику. Оновити «Головне» і таблицю пп. 1–8.
7. Фінал: `git status` чистий, `git log origin/…..HEAD` порожній, жодних моїх процесів (`pgrep -fa "queue_laptop|llamacpp_score"`; зупиняти лише власні за PID), advisor перед «готово», потім СТОП (E13 далі веде окрема сесія; заморозка експериментів — 3 січня, 5 січня за готових тез).

## 7. Обмеження й ризики

- **GPU-слот.** Ліміт 2 batch-GPU-сесій на акаунт, черга теж рахується; чужі агенти (survey: `tenzo-survey-norot2` у черзі; e13/colab) займають слоти. Запуск 3B може затриматись або не відбутись — тоді у звіті чесно «не запущено». 3B потребує ≈ 0.5–1 год.
- **Час ноута.** Сітка 0.5B — години (CPU спільний із чужими процесами); порядок «по конфігураціях» гарантує повні пари on/off для початкових конфігурацій при ранній зупинці. Не запускати другий важкий процес (пам'ять 4–6 ГБ вільно).
- **Нові непроведені на реальних даних скрипти:** `ggmlbridge_e13_csv.py`, шаблон `kaggle_ggmlbridge_e13.py`, `ggmlbridge_laptop_queue.sh` (як файл); `ggmlbridge_olmo_w1.py` перевірено лише на синтаксис (дані OLMo з'явились щойно).
- **Грецька:** усі 32 вікна > 511 токенів (до 1039) — окремий виклик з `n_ctx` 1280 і власною базою; це положення B-A6, не змінювати.
- **Питання, які лишаються за власником** (у §9 звіту): узгодження E13 A1 (без обрізання; ids перебудувати за A1 — це стосується E13-L Colab-сесії, не цього мосту), правило для грецької, чи рахувати 7B у вердиктах.
- Позначка 7B: «V2 за A4 (постфактум); V4 пройдено; llama.cpp ≈ fp32-подібний еталон до 0.0008» — ставити **скрізь**, де 7B у таблицях; у заголовкові підрахунки не входить.
