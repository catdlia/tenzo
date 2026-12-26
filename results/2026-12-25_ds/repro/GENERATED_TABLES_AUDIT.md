# Аудит `paper/WRITE_ME.md` і `paper/latex/generated/*.tex` (read-only)

Дата: 2026-12-26. Читано лише `git show`:
- `origin/claude/2026-12-22-paper` @ `c21cf8e3` (`paper/WRITE_ME.md`, `paper/latex/generated/*.tex`, `paper/latex/main_8.tex` для контексту);
- закриті JSON: `origin/claude/2026-12-22-bits` @ `26e59264` (дані ті самі, що в `6b384dbf`; після `6b384dbf` лише PLAN/REPORT і `fix(gguf)` для D-A9);
- `NUMBERS.md`: `origin/agent2/2026-12-24-agy` @ `31eaf3d9`.
Нічого в `paper/` не змінювалося; дані незакритих D-A9/16/17/18/19/20/21 не відкривалися.

## Підсумок

- `WRITE_ME.md`: **1 явно застарілий TODO** (числа пулу/20 моделей), **1 застарілий пункт у «Що ще може змінитися»** (Q4_K_M уже внесено), **1 двозначність** («переклад як завдання»), плюс дрібні відставання: у line 24 не згадано 0.24/обидва корпуси (у main_8.tex уже є), line 5 без «кеш/ваги» (абстракт уже виправлено).
- Згенеровані `.tex`, які реально входять у `main_8.tex`: `tab_siblings.tex`, `tab_text_cost.tex`.
  - `tab_siblings.tex`: усі перевірені закриті величини збігаються, **крім одного округлення** (`Mistral-7B cache, WMT24++`, DE: `-0.48` проти `0.485038` → `0.49`). Питання `†` на 4B WMT24++ paper закрив у `c21cf8e3` текстом «first pair is a finding, on both corpora (0.25, 0.24)», тож таблиця з `†` на обох 4B рядках тепер узгоджена з текстом (але WRITE_ME line 24 досі згадує лише 0.25).
  - `tab_text_cost.tex`: колонка `r` по моделях і середнє збігаються з `gguf.json`; нижня межа r `0.54` — це власний бутстреп seed paper (`numbers_short.md`: 0.539; JSON 0.5504), **не розбіжність** (agy/ds_agy_18); інші колонки — paper-only (`results/paper/recount_gguf.txt`), у закритих JSON їх немає (агрегат збігається з `expected_numbers.json` G8).
- Решта 9 файлів (`numbers.tex`, `grid_on_R/rel`, `grid_off_R/rel`, `tab_langs`, `tab_models`, `tab_slavic`, `tab_summary`) **не входять у `main_8.tex`** (там лише `\input{generated/tab_siblings}`, `\input{generated/tab_text_cost}`, `\input{pending}`); їх джерело — `results/paper/numbers_v2.json`, якого немає серед закритих JSON bits; перевірити числа без відкриття незакритих даних/D-A9 неможливо. Внутрішня неузгодженість: `tab_summary.tex` пише «Rotation on: 19 models, 12 families», тоді як закритий/статейний пул — 19 моделей, **13 родин** (`main_8.tex` line 93/185, `NUMBERS.md`); треба з'ясувати, чи це інший пул/стара таблиця.

## 1. `WRITE_ME.md` — застарілі TODO/неточності

| Місце | Що написано | Що зараз у `main_8.tex` / закритих даних | Дія |
|---|---|---|---|
| рядок 16, розділ 5 | «**Числа розділу зміняться раз, після 26.12** (20 моделей, буде близько 0.63)» | `main_8.tex` @c21cf8e3 уже має Qwen3-8B (`-0.04 [-0.18, 0.16]`, anchors 8/11/23/32, line 200) і «all 25 models ... +0.63 [0.49, 0.77]» (line 201); у тексті немає 20-модельного пулу; при цьому line 93/185 досі 19 моделей (пул A) | Прибрати/переписати TODO: або оновити пул 19→25 (або 20) разом з рисунком, або пояснити, що 19 — пул A, а 25 — окреме речення; не лишати «буде близько 0.63» як майбутнє |
| рядок 33, «Що ще може змінитися» | під заголовком «Що ще може змінитися» стоїть «**«Брати» у справжньому Q4_K_M:** уже є (26.12), рядки в таблиці 1 і пункти в 4.2.» | Q4_K_M уже внесено в `main_8.tex` (line 140-141) і в таблицю | Перенести з «може змінитися» в «уже зроблено», інакше виглядає як відкритий пункт |
| рядок 32 | «core рахує ще кілька дослідів (**переклад як завдання**, контрольоване довчання, друга база 9B)» | D-A11 (англійська як переклад) уже в `main_8.tex` line 194-195; якщо йдеться про D-A17 (якість перекладу/chrF) — він справді ще не в тексті; контролювання довчання (D-A16) і друга база 9B (D-A18) теж не в тексті | Уточнити назву: «D-A17 (якість перекладу)»; прибрати «переклад» якщо це про вже внесений D-A11 |
| рядок 5 | «Це видно в трьох парах із чотирьох...» без уточнення «кеш» | ваги — 4 з 4 (`weights_siblings*.json`, `da13_weights.json`: Llama-2 weights 0.300), кеш — 3 з 4 (`da13_cache.json`: Llama-2 NTREX PL lower −0.0049); у `main_8.tex` @c21cf8e3 абстракт уже виправлено («on the simulated cache; under simulated weights in all four»), але WRITE_ME line 5 досі без уточнення | Узгодити WRITE_ME з новим абстрактом |
| рядок 17 | «Q4_K_M: r 0.79 [0.54, 0.93]» | `gguf.json` @26e59264: `order = 0.7917 [0.5504, 0.9341]`; 0.54 — власний seed paper (`numbers_short.md`: 0.539), не розбіжність (agy/ds_agy_18) | Нічого не міняти; можна додати примітку про власний seed |
| рядок 24 | «Перша пара це знахідка: 0.25» | `main_8.tex` @c21cf8e3: «first pair is a finding, on both corpora (0.25, 0.24)»; `tab_siblings.tex` має `†` на обох 4B рядках — узгоджено; WRITE_ME досі не згадує 0.24/обидва корпуси | Додати «на обох корпусах: 0.25 і 0.24» для повноти |
| рядок 32 | «Назва лишається: друга німецька модель...» | `main_8.tex` line 32: «working title; ... it may stay; the owner decides» | Узгодити формулювання: рішення за власником, а не «лишається» |
| рядок 24 | «Воно спрацювало на двох інших базах, Gemma-2 і Mistral» | Четверта база Llama-2 — «не встановлено»; формально інших баз три (Gemma-2, Mistral, Llama-2) | Уточнити «на Gemma-2 і Mistral; на Llama-2 не встановлено» (далі в абзаці вже сказано) |

Решта чисел у `WRITE_ME.md` (0.25, 0.50, 1.01, 0.21, 0.43, 0.84, 0.30, 0.88/0.76, 1.36/0.66/1.02/1.12/1.56/0.58, 0.17/0.41/0.85, 0.28/0.79, 0.44/0.56, 0.46/0.44, 0.53 [0.34,0.74], 0.60/0.32/0.66/0.29, 0.64/0.73, -0.04/0.03/0.18, 0.19–40%→переформульовано) відповідають `main_8.tex` і закритим JSON (де вони є закриті); точкові числа/вердикти збігаються; межі CI 0.64/0.54 (і 0.29/0.80 у main_8.tex) — власний бутстреп seed paper (`numbers_short.md`), не розбіжності (agy/ds_agy_18).

## 2. `tab_siblings.tex` — звірка з закритими JSON

Джерело заголовка: `results/paper/sibling_table.json` і `siblings_q4km.json` (гілка paper; самі JSON не відкривали — вони не в закритих bits JSON).
Перевірено всі величини, які можна порахувати з `cache_siblings.json`, `weights_siblings.json`, `weights_siblings_9b.json`,
`weights_siblings_7b.json`, `weights_control_7b.json`, `da12_q4km.json`, `da13_cache.json`, `da13_weights.json`.

**Збігається (округлення в межах половини одиниці):**
- 4B cache NTREX/WMT: mean+CI (.25 [.21,.29] / .24 [.20,.28]), UK +0.26/+0.25, BG -0.23/-0.23 — з `cache_siblings.json`;
- 4B weights NTREX: усі 7 клітинок = `Bggpt delta - Mamaylm delta` (DE +.080, CS +.060, PL +.104, BG −.180, UK +.249, TR +.098, EL +.073), mean .21 [.19,.24] — з `weights_siblings.json`;
- 4B Q4_K_M NTREX: effect .17 [.15,.20], UK +.18, BG −.17, placebo .03 — з `da12_q4km.json` (first/second/placebo_max);
- 9B cache NTREX/WMT: .50 [.44,.55]/.49 [.43,.54], UK .54/.39, BG −.45/−.59 — з `cache_siblings.json`;
- 9B weights NTREX: .43 [.39,.46], UK +.43, BG −.42, PL −.02 — з `weights_siblings_9b.json` дельт;
- 9B Q4_K_M: .41 [.37,.46], UK +.43, BG −.40, placebo .08 — з `da12_q4km.json`;
- Mistral-7B cache NTREX: 1.01 [.95,1.07], PL +1.36, DE −.66 — з `cache_siblings.json`;
- Mistral-7B cache WMT24++: mean .92 [.87,.97], PL +1.35 — з `cache_siblings.json` (DE — **див. нижче**);
- Mistral-7B weights NTREX: .84 [.79,.90], DE −.50, PL +1.19, UK −.58 (з `weights_siblings_7b.json` дельт), CS +.21, TR +.38, placebo .48 — з `weights_control_7b.json` (знак CS/TR: таблиця +0.21/+0.38 проти JSON «dearer in Bielik» −0.2106/−0.3795; узгоджено за конвенцією таблиці);
- Mistral-7B Q4_K_M: .85 [.79,.90], PL +1.28, DE −.41, BG +.00, UK −.18, TR +.44, placebo .31 — з `da12_q4km.json` (`first/second/untaught_signed/placebo_max`);
- Llama-2-7B cache NTREX: .35 [.30,.41], PL +.14, DE −.56, CS −.41, BG −.41, UK −.42, TR −.17, EL −.09 — з `da13_cache.json` (`per_token`/`untaught`);
- Llama-2-7B cache WMT24++: .32 [.27,.36], PL +.27, DE −.37 — з `da13_cache.json`;
- Llama-2-7B weights NTREX: .30 [.27,.33], PL +.21, DE −.39, UK −.13 — з `da13_weights.json`.

**Розбіжності / відкриті питання:**
1. **Округлення:** рядок `Bielik (PL) & cache, WMT24++`, стовпець `DE`: надруковано `$-0.48$`,
   а `cache_siblings.json["7b wmt24pp"]["deu"]["point"] = 0.4850378292579416` → до двох знаків **0.49**;
   (PL 1.354548→1.35, mean 0.919793 [0.869932,0.969156]→0.92 [0.87,0.97] — правильно). Треба виправити на `-0.49`
   або перевірити, чи таблиця рахувала інший рядок/значення; закритий JSON дає -0.49.
2. **`†` на 4B WMT24++ (ЗАКРИТО в paper `c21cf8e3`):** раніше таблиця ставила `†` («Found after the data») на обидва
   4B cache-рядки, а `main_8.tex` @47dedfca називав знахідкою лише «першу пару» (0.25); NUMBERS.md row 18 позначав це як
   **НЕ ЗБІГАЄТЬСЯ**. У `c21cf8e3` текст оновлено: «the first pair is a finding, on both corpora (0.25, 0.24)» —
   тепер таблиця і текст узгоджені; WRITE_ME line 24 досі згадує лише 0.25 (дрібне відставання інструкції).
3. **Не в закритих JSON bits:** інші (нетаught) клітинки cache-рядків, їхні placebo (0.05/.05/.02/.30/.05/.45/.39/.17)
   та placebo Llama-2/weights 4B тощо походять з `results/paper/sibling_table.json` / paper-перерахунків; у
   `cache_siblings.json` збережено лише дві навчені клітинки/mean/CI, тому ці клітинки цим аудитом не перевірені.
   Для weights-рядків усі клітинки, що є в `weights_siblings*.json`/`weights_control_7b.json`, перевірено вище.
4. **D-A14 не показано в таблиці** (Occiglot немає рядка; це окремий контроль у тексті, не помилка, але якщо v7
   має відтворювати всі закриті числа, D-A14 має бути в тексті/окремій таблиці, а не в `tab_siblings.tex`).

## 3. `tab_text_cost.tex` — звірка з `gguf.json`

- Колонка `r` по моделях: Falcon3 0.98 (0.9819), Gemma-2-2B 0.88 (0.8776), Granite 0.88 (0.8768), Phi-4-mini 0.82 (0.8224),
  Salamandra 0.94 (0.9429), TinyLlama 0.25 (0.2486), All six 0.79 (0.7917) — **усі збігаються** з `gguf.json.order.by_model/point`.
- **Нижня межа `95% lower limit` r: надруковано `0.54`**, `gguf.json.order.lo = 0.550447389...` → 0.55; але 0.54 відповідає власній бутстреп-вибірці paper (`numbers_short.md`: 0.539), це **не розбіжність** (agy/ds_agy_18; підтверджено `expected_numbers.json` G2_lo=0.539 tol 0.015). Верхня 0.93 збігається.
- Інші колонки (`Tokens`, `Cache`, `Weights`, `Q4_K_M`): у закритих JSON bits цих табличних значень немає
  (джерело — `results/paper/recount_gguf.txt`); агрегат рядка `All six` (1.91 / 2.88 / 2.93 / 2.78) збігається з
  `expected_numbers.json` G8_* (point). Окремо не перевірялося без paper-джерела.

## 4. Решта `paper/latex/generated/*.tex` (не входять у `main_8.tex`)

Перевірено `git show` усі 11 файлів; у `main_8.tex` підключені лише `tab_siblings` і `tab_text_cost`.
`numbers.tex` (1108 `\newcommand`), `grid_on_R.tex`/`grid_on_rel.tex` (25 рядків), `grid_off_R.tex`/`grid_off_rel.tex`
(21 рядок), `tab_langs.tex` (7 рядків), `tab_models.tex` (25 моделей), `tab_slavic.tex` (5 рядків), `tab_summary.tex`
(2 блоки) походять із `results/paper/numbers_v2.json` (paper-гілка). Цих чисел немає в дозволених закритих JSON bits
(`cache_siblings`, `weights*`, `gguf`, `direction`, `nbsp_check` тощо); відкривати `numbers_v2.json`/сирі дані
незакритих D-A9/16/17/18/19/20/21 не можна, тому числову звірку тут не робили — позначено чесно.

Що знайдено без порівняння з сирими даними:
- **`tab_summary.tex`**: рядки заголовків «Rotation on (default): **19 models, 12 families**» і «Rotation off:
  17 models, 11 families». Закритий опис пулу (`main_8.tex` lines 93, 185; `NUMBERS.md`; `release pkg_src`
  `POOL_A_DIRS`) — **19 моделей, 13 родин**. Розбіжність «12 vs 13 families» треба перевірити/пояснити (можливо,
  таблиця з іншого пулу або застаріла); якщо вона потрапить у статтю — це неузгодженість із закритим числом 13 родин.
- **`tab_models.tex`**: 25 рядків (відповідає «all 25 models» у main_8.tex line 201); інших закритих перевірок немає.
- `numbers.tex`: 1108 макросів; синтаксично читається, але немає відповідника в закритих JSON; перевіряти окремо
  після відкриття потрібних даних або прибрати з v7, якщо не використовується.
- `grid_on_*`/`grid_off_*`: містять Qwen2.5/Qwen3-8B/тощо і великі відсоткові значення; це не частина `main_8.tex`;
  без відповідних закритих даних не аудитувалися (не відкривати D-A9 сирі дані).
- `tab_langs.tex`, `tab_slavic.tex`: 7 мов / 5 слов'янських рядків; джерело paper-only; синтаксис рядків коректний.

## 5. Висновок для v7 (аудит paper)

1. `tab_siblings.tex`: виправити `Mistral-7B cache WMT24++ DE` `-0.48` → `-0.49`; закрити питання `†` на 4B WMT24++
   (або прибрати з таблиці, або додати в текст, що WMT24++ 4B теж знайдена після даних).
2. `tab_text_cost.tex`: r-колонка ОК; нижня межа 0.54 — власний seed paper (0.539), не помилка.
3. `WRITE_ME.md`: прибрати застарілий TODO «20 моделей, буде 0.63» (у main_8.tex уже 25 моделей/Qwen3-8B),
   перенести Q4_K_M зі «Що ще може змінитися» в «уже є», уточнити «переклад як завдання» (D-A17 — так; D-A11 уже в тексті),
   узгодити «три пари з чотирьох» для кеша vs ваг (у WRITE_ME line 5; абстракт paper уже виправлено), додати 0.24/обидва корпуси
   в line 24; «19–40%» WRITE_ME вже оновив у c21cf8e3 на «від п'ятої частини до двох п'ятих».
4. `tab_summary.tex` (якщо лишається в пакеті/статті): з'ясувати «19 моделей, 12 родин» проти закритих 13 родин;
   решта `numbers.tex`/`grid_*`/`tab_langs`/`tab_models`/`tab_slavic` не входять у `main_8.tex` — не включати в v7
   без окремої перевірки або позначити як paper-only.
