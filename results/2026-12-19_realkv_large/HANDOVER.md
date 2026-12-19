# HANDOVER: C5-B і E13-L (Colab A100) — передача іншій сесії (OpenCode)

Написано 19.12.2026 (вечір) агентом Colab (Claude Code, гілка `claude/2026-12-19-colab`). Причина: ліміт Claude; рішення власника. **Жодного скору C5-B чи E13-L ще не існує, ВМ не виділено.**

## 1. Стан на момент передачі

| Що | Значення |
|---|---|
| Colab | `colab sessions`: «No active sessions found on server»; `colab usage` о 16:12 UTC: **баланс 540.67**, rate 0.00/hr, active assignments 0 |
| Витрата сесії | 598.25 → 540.67 = **57.58 units** (H6 en/uk, H6 pl/bg/cs 15.97, C5 25.41, решта — C1–C4). Нічого не списано за цей відрізок: 21 спроба виділити A100 дали HTTP 503 (14:20–16:12 UTC), без списання |
| Ліміти (власник) | **сесія ≤ 130 units** (лишилось ≤ 72.4); **C5-B ≤ 25**; **E13-L ≤ 40**; разом очікується ≈ 45–55 |
| Цикл виділення | зупинений (pid 289704 вбито), фоновий watcher зупинено |
| Гілка | `claude/2026-12-19-colab`, усе запушено; нічого, що не закомічено, окрім цього файла й `scripts/colab/handover/` |

### Коміти цього відрізка (після звіту C5 `59c8b6a`)

| Коміт | Що |
|---|---|
| `e0245e3` | **Поправка C5-A1** у `results/2026-12-19_realkv_large/PLAN.md` (повтор C5 з вимкненим обертанням) + зміни `scripts/colab/job_realkv_large.py`; **до даних** |
| `8f837d7` | `collect_realkv_large.py --rotoff`, `scripts/colab/rot_compare_realkv_large.py` (описове порівняння rot off − rot on з парним бутстрепом; тест на копії C5 — різниці рівно 0) |
| `4947cea` | Рішення власника: якір 7B рахується з позначкою «V2 за A4 (постфактум); V4 пройдено» (змінився лише стовпець `v2_status`) |
| `cda8c35` | **План E13-L** `results/2026-12-19_e13_large/PLAN_E13L.md` (хеш плану E13, оцінка, гейт, порядок урізання), `ids/` (32 вікна FLORES × 16 мов × 2 родини токенізаторів), `scripts/prepare_e13_large_ids.py`, `scripts/e13_large_table.py`, стадії `e13l` і `own` у job |
| `95a0fbf` | job записує, чи збігається тензорний підпис нового GGUF з C5; `scripts/colab/collect_e13_large.py` |
| (цей) | `HANDOVER.md`, `scripts/colab/handover/` (цикл виділення, оркестратор моделі, `mkdirs.py`, `c5_poll.sh`) |

## 2. ГОЛОВНЕ: ids E13-L треба перебудувати за A1 (рішення власника)

Мої ids в `results/2026-12-19_e13_large/ids/` зроблено з **обрізанням вікон до 511 токенів** (мій вибір, бо A1 коордінатора ще не було). Власник приймає для E13 поправку **A1 без обрізання** (n_ctx ≥ найдовшого вікна), вона з'явиться в `origin/claude/2026-12-20-e13`. **Тому E13-L не стартувати, поки: (а) A1 не прочитано, (б) ids не перебудовано за нею, (в) у `PLAN_E13L.md` не дописано поправку `E13L-A2` (хеш A1, нове вікнування, нова оцінка), закомічену й запушену ДО першого скору E13-L.**

Що саме зачіпає зміна:
- `scripts/prepare_e13_large_ids.py`: прибрати обрізання (`encode_cut`, `MAX_TOK`); `--control en=…`, `--control uk=…` лишити (EN/UK мають і далі збігатися байт-у-байт з T53; якщо A1 міняє і це — EN/UK з C5/C5-B для повторного використання вже не годяться, і `REUSE` у `job_realkv_large.py` та `scripts/e13_large_table.py` треба змінити). Тексти для V1 (`e13l_texts_<family>.json`, **сирий текст, не комітити**) генерує той самий скрипт у `--texts-out` (зараз `$SP/e13/`).
- Вікна довші за 512 токенів: за моїми підрахунками без обрізання ~205 тис. токенів на прохід для Qwen (було 166 тис.: ell 29 142, kat 30 951, hin 26 054, kaz 17 683) і ~142 тис. для Gemma-2 (kat 21 377). Оцінка часу зросте приблизно на 25% (Qwen) і 4% (Gemma), плюс квадратична вартість уваги на довших вікнах: **перерахувати оцінку units у E13L-A2**. Перевірити на ноуті (CPU-збірка `~/tenzo-refs/llamacpp-build-cpu/llamacpp_score`, 1 вікно), як скорер вибирає `n_ctx` для вікна > 512 (зараз лог каже «longest window N ids, n_ctx N»; для 512 було 512) і чи `--n-ubatch` треба змінювати.
- `scripts/e13_large_table.py`: у перевірці `kv_bytes_check` захардкоджено `* 512` (n_ctx) — взяти `n_ctx` з заголовка скор-файла; `n_windows`/`n_chars` беруться з `ids/meta_e13l_<family>.json` (перегенерується).
- `PLAN_E13L.md` §1 «Length rule» і §6 більше не відповідають дійсності після A1 — не правити на місці, дописати поправку.

## 3. Що лишилось зробити, по черзі

1. `git fetch origin claude/2026-12-20-e13`; прочитати A1 (`git show origin/claude/2026-12-20-e13:results/2026-12-20_e13/PLAN.md` та файли поправок). Перебудувати ids, дописати `E13L-A2`, комміт+push **до даних**.
2. Виділити A100 (команди — §4), запускати **по моделі**: C5-B (`ROT=off`) → E13-L на тому самому GGUF (`KEEP_GGUF=1`): 14B → 32B → Gemma-2-27B-IT; BgGPT-27B лише C5-B (без E13-L), лише якщо вкладаєшся в 25 units. Один GGUF на модель = економія ≈ 8 units. Перевір диск: `df` друкується на setup; peak 32B ≈ 100 ГБ без збережених GGUF.
3. Після **першої моделі** (14B) — поправка з **виміряною** оцінкою units для решти (E13-L; вимога власника), до даних 32B і Gemma. Гейт: модель стартує, якщо (витрата фази) + 1.3 × (оцінка моделі) ≤ ліміт фази (25 / 40).
4. Після кожної моделі: pack → `colab download` → sha256 VM = ноут → розпакувати в НОВУ теку → збирачі (§6) → комміт+push. Втрата ВМ тоді коштує лише модель у роботі.
5. `colab stop -s c5b` одразу після останнього потрібного скору; `colab sessions` порожній; `colab usage` до/після.
6. Аналіз і звіти (§6–§7): `rotoff/verdict.json`, `rotoff/table_realkv.csv`, `rotoff/rot_compare.csv`, `table_e13_large.csv`, `kv_bytes_check.csv`; **§12 у `REALKV_LARGE_REPORT.md`** (C5-B), **`results/2026-12-19_e13_large/E13L_REPORT.md`**, оновити таблицю станів і додати розділ у `results/2026-12-18_kvlib/COLAB_REPORT.md` (§1 і новий §13 — за зразком §12 про C5): units по фазах, журнал рішень, що не заявляється, питання власнику.
7. Кінцевий стан: коміт+push, `git status` чистий, `colab sessions` порожній.

## 4. Команди

Усі з кореня репозиторію (`/home/illia/CLionProjects/tenzo-colab`), нічого не вмикати з токенами. **Токен HF не використовується**: job видаляє `HF_TOKEN` з оточення; моделі публічні (Gemma — дзеркало `unsloth/gemma-2-27b-it`, sha256 шардів з Hub перевіряється проти `results/2026-12-19_realkv_large/sources.json`).

```bash
export SP=/tmp/tenzo-colab-scratch; mkdir -p $SP        # робоча тека поза репо
export REPO=$PWD
# 0) перед усім: A1 -> ids -> E13L-A2 -> push (див. §2/§3)
# 1) цикл виділення (A100-SXM4-40GB, ніколи інший тип; чергує --high-mem; 2 хв між спробами; здається через 3 год)
nohup nice -n 19 scripts/colab/handover/c5b_loop.sh > $SP/c5b_loop.log 2>&1 &     # сесія називається c5b
#    після READY цикл сам: mkdirs, upload job (scripts/colab/job_realkv_large.py -> /content/job_rkl.py) і FLORES-тексти C5
#    (~/tenzo-refs/datasets/flores200/{windows_flores_texts,flores11_texts}.json), STAGE=setup (перевірка GPU, клони T53 1f62af8, llama.cpp 7b923e6,
#    OWN_COMMIT=HEAD), STAGE=build (CUDA, ≈14 хв), STAGE=dl MODEL=qwen2.5-14b. Лог: "=== DONE: VM c5b is running".
# 2) по моделі (оркестратор: wait build/dl -> own checkout -> upload E13-L текстів -> C5-B proc ROT=off -> dl наступної -> E13-L -> pack -> download -> sha256)
#    usage: c5b_model.sh MODEL E13L(yes|no) NEXT(model|none); тексти E13-L очікуються в $SP/e13/e13l_texts_{qwen,gemma2}.json
OWNC=$(git rev-parse HEAD) nohup nice -n 19 scripts/colab/handover/c5b_model.sh qwen2.5-14b yes qwen2.5-32b > $SP/m_14b.log 2>&1 &
#    далі: qwen2.5-32b yes gemma-2-27b-it ; gemma-2-27b-it yes bggpt-gemma-2-27b-it-v1.0 ; bggpt-gemma-2-27b-it-v1.0 no none  (останній — лише C5-B)
```

Ручні кроки (якщо оркестратор не годиться). Стадії job: `colab exec -s c5b --timeout 100 --env STAGE=<стадія> [--env K=V] -f scripts/colab/job_realkv_large.py`

| STAGE | Env | Що |
|---|---|---|
| `setup` | `OWN_COMMIT`, `EXPECT_GPU=A100-SXM4-40GB` | клони, pip, перевірка GPU (assert) |
| `own` | `OWN_COMMIT=<коміт>` | перевести клон цієї гілки на ВМ на пізніший коміт (ids E13-L, скрипти) — **обов'язково після A1-ids, бо цикл клонує HEAD на момент старту** |
| `build` / `dl` / `proc` / `e13l` | `MODEL=…` (`proc`: `ROT=off`, `KEEP_GGUF=1` якщо далі E13-L) | фонові стадії; готовність — файл `/content/job_<tag>.done` |
| `poll` | — | стан фонових задач, диск, пам'ять, GPU (рядки `== tag: FINISHED exit=0`) |
| `pack` | `MODEL=…` і `ROT=off` (C5-B) або `E13L=1` (E13-L) | `/content/out_<model>-rotoff.zip` або `-e13l.zip`, друкує sha256 |

```bash
colab download -s c5b /content/out_qwen2.5-14b-rotoff.zip $SP/c5b_dl/out_qwen2.5-14b-rotoff.zip   # теж -e13l.zip
sha256sum $SP/c5b_dl/out_qwen2.5-14b-rotoff.zip      # має збігтись з sha256, який надрукував pack на ВМ
colab usage; colab sessions; colab stop -s c5b       # у кінці; потім знову sessions (порожньо) і usage
```

Токени/секрети: **`colab upload` при 500-й помилці друкував проксі-токен ВМ у вихід інструмента — не копіювати вихід у репо, звіти, логи.** Нічого з `.env`, ключів.

## 5. Як перевіряється, що обертання справді вимкнене

llama.cpp `7b923e6` (`src/llama-kv-cache.cpp` рядки ≈ 302–336): K і квантований V обертаються перетворенням Адамара **за замовчуванням**; `LLAMA_ATTN_ROT_DISABLE=1` вимикає (`atoi(...) != 0`); обертання потребує `ggml_is_quantized(type)` і `head_dim % 64 == 0` (всі моделі C5 мають head_dim 128, тому K `n_rot_k = 128`, V `n_rot_v = 64`; `f16/f16` не обертається). Лог містить `llama_kv_cache: n_rot_k = N`, `n_rot_v = N` на кожен контекст і при вимкненні рядок `attention rotation force disabled (LLAMA_ATTN_ROT_DISABLE)`.
- Змінна ставиться **явно** в оточення процесу скорера (`ROT_ENV`), ніколи не успадковується (`ENV.pop` на старті).
- C5-B (`proc` з `ROT=off`): перед сіткою проба 1 вікно `q4_0/q4_0` двічі (змінна не задана → `n_rot_k` ≠ 0; задана → 0, 0 і рядок «force disabled»); після кожного прогону сітки сирий лог (до обрізання!) парситься `rot_report()`; невідповідність → `AssertionError`, модель зупиняється.
- E13-L (`e13l`): те саме для кожного виклику (`run_e13l_calls`): rot off — усі `n_rot_*` = 0 і є «force disabled»; rot on — десь `n_rot_k` > 0 і немає «force disabled». Результат у `meta.json` (`rot_probe`, `e13l_calls.<tier>_<on|off>.rot`).
- Перевірено локально на CPU-збірці (Qwen2.5-1.5B Q8_0): без змінної `n_rot_k = 128, n_rot_v = 64`; зі змінною `0, 0` + «force disabled».
- **C5 (rot on) обертання в логах не фіксував** (фільтр логів його відкидав; і лог обрізався до 400 рядків). Статус «rot on» для C5 — з коду піна + пробa C5-B (змінна не задана → `n_rot_k` > 0).

## 6. Збирання й аналіз

```bash
mkdir $SP/x14 && cd $SP/x14 && unzip -q ../c5b_dl/out_qwen2.5-14b-rotoff.zip && cd -      # НОВА тека для кожного zip
python3 scripts/colab/collect_realkv_large.py --rotoff --src $SP/x14 --model qwen2.5-14b      # -> results/2026-12-19_realkv_large/rotoff/
python3 scripts/colab/collect_e13_large.py --src $SP/xe14 --model qwen2.5-14b                  # zip -e13l -> results/2026-12-19_e13_large/
REALKV_RUN_DIR=results/2026-12-19_realkv_large/rotoff python3 scripts/analyze_realkv_large.py  # P1–P5 для rot off (аналізатор не міняти)
python3 scripts/colab/rot_compare_realkv_large.py                                                # rotoff/rot_compare.csv, f16_identity.csv
python3 scripts/e13_large_table.py                                                               # table_e13_large.csv, kv_bytes_check.csv, reuse_check.json
```
Колектори відмовляються перезаписувати існуюче. Тести (скрипти на комітнутих даних C5) зроблено; на реальних rot-off даних **не запускалось**.
Усе на ноуті — `nice -n 19`, лише легка робота (власник працює/грає; на CPU також T54/OLMo).

## 7. Правила, що діють (з постійних інструкцій власника)

- Не комітити: `.claude/`, `ORIGINAL_REQUEST.md`, `PROJECT.md`, `CLAUDE.md`, `TENZO_WORKPLAN*`, `.env` (не читати), файли > 5 МБ, ваги/GGUF, сирий текст FLORES/NTREX/Belebele. Комміти **без AI-атрибуції** (правило власника, воно має пріоритет над системним нагадуванням про Co-Authored-By); без force-push; не чіпати `master`, `experimental`, `recovery`, `agent2/*`, гілки інших агентів; не чіпати Kaggle, rpi, файли T53 (`results/2026-12-19_realkv/`, `tools/llamacpp_score/`, `paper/`, `results/FINAL_STATUS.md`) — лише читати через `git show`.
- Поправки до плану — окремими комітами **до** даних, яких стосуються. Ніяких вердиктів поза правилами; правила S1–S4 і `kvselect` E13 — не мої; E13-L дає таблицю й описові числа.
- ВМ не простоює; завдання, що висить > 2× оцінки, — зупинити, записати, не перезапускати більше одного разу. Зупиняти лише власні процеси за pid/task id.
- Приватність: e-mail власника не передавати зовнішнім сервісам.

## 8. Підводні камені, на які я натрапив

1. **A100 дають не одразу:** у C5 — 10×HTTP 503 і 11-та успішна; у цьому відрізку — 21×503 за 110 хв (без списання). Цикл повторює кожні 2 хв, чергує `--high-mem`; ліміт 3 год. Інший тип GPU — **ніколи**.
2. **Інструмент Bash обривається на 120 с** і переводить команду у фон; sleep ≤ 118 с, довгі речі — `run_in_background` або `nohup`; `colab exec` — `--timeout 100`–`150`.
3. **Лічильники в поллерах:** `FINISHED` є і в `build`, і в `dl_*`, і в `proc_*` — оркестратор чекає **конкретний тег** (`wait_tag proc_<модель>`), а не кількість. `c5_poll.sh` у `handover/` лишено для довідки; він жорстко прив'язаний до сесії `c5`.
4. **`trim_log` обрізав логи до 400 рядків**, тому в C5 рядки `KV buffer size` лишились лише для перших конфігурацій. Нові логи йдуть через `trim_log_lean` (лише рядки скорера, `KV buffer`, `n_rot_*`, offload, помилки) — але rot-стан парситься з **сирого** логу ДО обрізання.
5. **Ключі в аналізаторі:** директорія `<модель>.<backend>.<wtype>` розбивається `rsplit(".", 2)` — мітка backend **без крапок** (`cuda-a100-rotoff`); аналізатор відмовляється порівнювати різні backend у вердикті → rot on/off порівнює окремий скрипт. `v2s()` читає статус V2 по корпусу (`<ключ>@<корпус>` = `not_run` для FLORES-32 Gemma).
6. **V2 для 32B/Gemma йде на CPU ВМ** (на піні `HFRunner` не працює з шарами на cpu/disk при CUDA); у C5-B V2 і V4 **не повторюються** (на `f16/f16` обертання немає — доведено рядками коду; замість них — ідентичність `f16/f16` з комітнутим C5: `identity_f16`, `f16_identity` у `meta.json`). Статус V2 для rot-off рядків «успадковано з C5».
7. **Диск ВМ:** VM-диск не вимірювався заздалегідь; `df` друкується на setup і перед кожним завантаженням; safetensors видаляються одразу після V1/конвертації (правило власника: bf16 на ВМ видаляється одразу після використання); GGUF — після сітки, окрім `KEEP_GGUF=1`.
8. **`own`-стадія потрібна:** цикл клонує `HEAD` у момент старту, а ids/скрипти E13-L з'явились у пізніших комітах — без `STAGE=own` ВМ не побачить `results/2026-12-19_e13_large/ids/`.
9. **Лаптоп:** запускати нічого важкого; локальний тест скорера на CPU-збірці під `nice -n 19` конкурує з чужим OLMo-процесом і йде повільно (перший тест із 2 мовами × 11 конфігурацій не дочекався — зупинено мною; швидкий тест 1 вікно × 1 мова пройшов). Не чіпати чужі процеси `llamacpp_score`.
10. **Зміна `analyze_realkv_large.py`** (`2838d87`) уже давно в C5; не змінювати розрахунки. У C5-B/E13-L нових правок аналізатора немає.
11. **Модельні відмінності:** якір Qwen2.5-7B **не** входить у C5-B (список власника: 14B, 32B, Gemma-27B; BgGPT — якщо вкладешся). `q5_1` не входить в сітку C E13.
12. **Не заявляти:** жодних вердиктів S1–S4; нічого про японську, крім чисел; нічого для мов, чиї вікна не повні/обрізані, як про цілі вікна; нічого про моделі, що не запускались; порівняння між пристроями поза `source`.

## 9. Відкриті питання до власника (з моїх звітів)

Статус рядків V2-lite для E13-L (успадковано з C5, не запущено на вікнах E13); чи повторювати EN/UK з C5/C5-B як `source = c5/c5b` (інший сеанс ВМ); чи потрібен V2-lite на вікнах E13 (≈ 16 хв CPU на Gemma, ≈ 14 хв на 32B); решта питань C5 — в `REALKV_LARGE_REPORT.md` §8 і `COLAB_REPORT.md` §12.5.
