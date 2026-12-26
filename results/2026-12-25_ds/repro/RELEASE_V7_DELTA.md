# Release package v7: чек-лист дельти (read-only аудит v6)

Дата: 2026-12-26. Читано лише через `git show`:
- release v6: `origin/agent2/2026-12-24-agy:release/` (`sources.json`, `build.py`, `expected_numbers.json`, `pkg_src/*`, `check_anonymity.py`, `BRIEF.md`);
- закриті результати: `origin/claude/2026-12-22-bits` @ `6b384dbf` (перевірено, що `8060052e` D-A14, `27755b7f` D-A13, `84b3706c` D2 11 пар і `6b384dbf` D-A12 — його предки; `5159d63d` D-A11 теж предок; поточний tip `26e59264` має лише PLAN-комміти після нього);
- поточна стаття: `origin/claude/2026-12-22-paper` @ `c21cf8e3` (у v6 `sources.json` ще `e4727c0c`).
Нічого в `release/`, `paper/` чи інших гілках не змінювалося.

## 0. Головне

v6 зібрано до D-A13, D-A14, D-A12 і D2-11: `sources.json` pin `bits=1370bd02` (24.12 15:58) не містить ані нових каталогів даних
(`qra-7b`, `leolm-llama2-7b`, `llama-2-7b`, `bggpt-7b`, `occiglot-7b`, `gguf_da12`, `wq_da13`), ані нових JSON.
Крім даних і чисел, у v7 обов'язково захистити Pool A від двох нових моделей, які потраплять у `cache/support` і не є
адаптованими в `ADAPT_PAIRS` (`llama-2-7b-hf` — база, `occiglot-7b-de-en` — друга німецька), інакше 19-модельний Pool A
(і всі A1–A8, рисунок 1) зміниться.

## 1. `release/sources.json`

1. Оновити `commits`:
   - `bits`: `1370bd02f5245550c7411a8cc59a8348de142ffb` → `6b384dbf` (повний хеш останнього закритого коміту D-A12;
     включає D-A13 `27755b7f`, D-A14 `8060052e`, D2-11 `84b3706c`, D-A11 `5159d63d`; після нього до
     `origin/claude/2026-12-22-bits` лише PLAN/REPORT і `fix(gguf)` для D-A9, які на дані пакета не впливають).
   - `bits_da11`: `5159d63dfaa6c06286049e63e9b5df861ac9f08d` можна лишити (це предок `6b384dbf`, дані `wmtrev` ті самі)
     або уніфікувати на `6b384dbf`.
   - `paper`: `e4727c0c74291115bbf2e34216ca98942a7b3624` → `c21cf8e3` (у `build.py` не використовується для даних,
     але pin має бути актуальним; текучі `big`, `colab`, `long`, `fix` не змінювати).
2. Оновити `description`: зараз «rows G1-G19 and D-A11/A12» → додати D-A13, D-A14, D-A12, D2-11 (нові рядки
   `numbers_short.md` Ґ22–Ґ27).
3. Додати два записи в `datasets` (було 18, стане 20):
   ```json
   {"id": "weights_gguf_da12", "ref": "bits",
    "src": "results/2026-12-22_support/gguf_da12", "dst": "weights/gguf_da12", "filter": "gguf"},
   {"id": "weights_wq_da13", "ref": "bits",
    "src": "results/2026-12-22_support/wq_da13", "dst": "weights/wq_da13", "filter": "wq_siblings"}
   ```
   `filter: "gguf"` уже бере `meta.json` + `ntrexgguf_*.csv`; у `gguf_da12` це 6 каталогів (`bggpt-4b.cuda`,
   `bggpt-9b.cuda`, `bielik-7b.cuda`, `leolm-7b.cuda`, `mamaylm-4b.cuda`, `mamaylm-9b.cuda`), 42 файли, ~0.079 MiB.
   `filter: "wq_siblings"` уже бере `meta.json` + `ntrexwq_*.csv`; у `wq_da13` це 5 каталогів (26 CSV + 3 `meta.json`
   = 29 файлів, ~0.557 MiB). Два файли `meta_bul.json` (`bielik-7b.legacy32`, `leolm-7b.legacy32`) поточний фільтр
   НЕ копіює — або явно залишити їх поза пакетом (вони не потрібні для чисел), або розширити фільтр і санітизацію
   (`meta_bul.json` містить `repo`/`revision`/`runs`, як звичайний `meta.json`).
4. існуючий `cache_support` (`results/2026-12-22_support/data`, `filter: "support_data"`) після підняття pin автоматично
   додасть 5 нових каталогів: `qra-7b.legacy32`, `leolm-llama2-7b.legacy32`, `llama-2-7b.legacy32`, `bggpt-7b.legacy32`,
   `occiglot-7b.legacy32` — по `meta.json` + `windows.csv` (10 файлів, ~1.22 MiB несжато; `tokens_summary.csv` у них немає).
   Разом нові дані ≈ 1.86 MiB до gzip/архіву (v6 був ~25.2 MiB unpacked / 18.7 MiB archive, тобто до 50 MiB ліміту
   запас лишається, але `build.py` + `check_anonymity.py` треба перезапустити й оновити цифри).
5. `meta/pairs.csv`, `meta/ADAPT_PAIRS.csv`, `meta/LANG_SUPPORT.csv` уже в `1370bd02` містять нові рядки (Llama-2/Qra-7b/
   LeoLM-Llama2/BgGPT-7B; порівняння `git diff 1370bd02 6b384dbf` порожнє) — їх переписувати не треба; `meta_p2_extra.csv`
   не змінювався. **Але** `p2_extra.csv` не має нових моделей, тому поправка на чутливість виходу для D-A13/D2-11 не
   рахується (див. §2, E8).

## 2. `release/pkg_src/scripts/*.py` — що мусить змінитися

### `metrics_core.py` (обов'язково, щоб не зламати Pool A/G)
- `pool_a_cells()` відбирає всі `models`, крім `adapted` із `ADAPT_PAIRS`; після експорту нових даних у моделях
  з'являться `llama-2-7b-hf` (`NousResearch/Llama-2-7b-hf`, база D-A13, не в `ADAPT_PAIRS`) і `occiglot-7b-de-en`
  (`occiglot/occiglot-7b-de-en`, D-A14, не в `ADAPT_PAIRS`). Обидва мають повний NTREX і потраплять у Pool A:
  19 моделей → 21, зламаються A1–A8/A11/A12? (A1/A2/A3/A5–A8/рис. 1 і `numbers.tex`/`tab_summary.tex`), а також
  `section_ab._compute_surcharge_csv` (`ms` бере з `cells`). Потрібно або обмежити `pool_a_cells` явним списком
  `POOL_A_DIRS` / виключенням `EXCLUDED_FROM_POOL = {"llama-2-7b-hf", "occiglot-7b-de-en"}`, або внести їх у явний
  exclude. Перевірити, що A1..A13 і G1..G19 лишаються байтно тими самими (19 моделей, 13 родин).
- `load_support_models()` і далі має повертати ці моделі для D2/D-A13/D-A14; не прибирати їх звідти.
- `load_p2_noise()` / `section_e._load_p2_map`: `_load_p2_map(d)` читає `tokens_summary.csv` без перевірки існування —
  для нових каталогів його немає; додати `if not store.exists(f"{rel_dir}/tokens_summary.csv"): return {}`.

### `section_e.py`
- `run()`: `dirs` зараз явний на 8 моделей; додати для D-A13/D-A14:
  `llama-2-7b`, `qra-7b`, `leolm-llama2-7b`, `bggpt-7b`, `occiglot-7b` (усі `.legacy32`, лежать у `cache/support`).
- **D2 (`E7`/`E8`)**:
  - після експорту нових даних `_d2(models,"ntrex")` природно дасть **11 пар** (Llama-2 має всі 7 мов NTREX),
    `_d2(models,"wmt24pp")` лишиться **8 пар** (у Llama-2 WMT лише eng/deu/pol, `_d2` відкидає пари не за всіма LANGS).
    Замінити очікування `E7_nt=0.554 [0.324,0.806], drop 0.324, n=9` на значення `d2_eleven.json`:
    `did=0.525978 [0.340368, 0.736921]`, `drop=0.311239 [0.164516, 0.485649]`, `n_pairs=11`,
    `share_positive=1.0`, `verdict="confirmed"`; `E7_wm`/`E7_wm_n` (`0.52`, `8`) не змінювати.
  - `E7_ng` (`non_gemma_only=True`) з новими Llama-2 парами стане 6 пар (було 4, `0.79`), `E7_l_nt`
    (`exclude_bases=("mistral-7b-v0.1",)`) стане 9 пар (було 7, `0.409`), `E7_l_wm` лишиться 6 (8−2 Mistral).
    У закритих JSON `d2_eleven.json` є лише 11-парний агрегат і `by_pair` (без non-Gemma/legacy), тому:
    або перерахувати ці два значення з нового коду й оновити `expected_numbers.json`, або явно зафіксувати
    історичні 9-парні фільтри (інакше буде DIFF). Це рішення треба зафіксувати в README/описах.
  - `E8` (без чутливості виходу): для нових моделей немає `p2` (`tokens_summary.csv`), `_d2(..., p2_noise)` їх пропускає,
    тому `E8` лишається 9-парним NTREX / 8-парним WMT (`E8_nt_dr=0.207`, `E8_wm_dr=0.27`, legacy 7/6 inconclusive).
    Додати явний assert/коментар, що для 11 пар поправка не рахувалася (як і в REPORT.md), і не намагатися
    застосувати 11-парний склад до E8.
- **D-A12 (`Q4_K_M` siblings, нові `E27_*`)**:
  - новий код читання `weights/gguf_da12/<model>.cuda/ntrexgguf_<lang>.csv` (eng + 7 мов; `scheme` `self`, `window`,
    `kl_sum`, `n`); формула — `½·log2` відношення KL на токен до англійської (не перетин кривих), як у `scripts/bits_da12.py`
    (перевірити за `da12_q4km.json`: пари 4b/9b/7b, `mean/first/second`, `verdict=REPEATED`, `placebo_max`, `anchor_free`,
    `bpw` з `meta.formats.Q4_K_M.bits_per_weight`, `windows_23_31`).
  - Вхідні дані: `gguf_da12`; `language pairs`: (mamaylm-4b/bggpt-4b, UK/BG), (mamaylm-9b/bggpt-9b, UK/BG),
    (bielik-7b/leolm-7b, PL/DE); `bpw` = 5.1174 / 4.97999 / 4.82404; gate усі `meta.gates.pass=True`.
- **D-A13 (`E22_*` Llama-2, `E23_*` Llama-2 who-pays, `E25_*` BgGPT-7B)**:
  - портувати `bits_da13.py`: `delta` (logkl з `u<L>`; `same_text` ділить на 1, `per_token` — на `n`), `half_log`,
    `pair` з `without_english` (`½ log2` різниці KL на L=16), `tokens_bits = 0.5·log2(sum_n_b[lang]/sum_n_a[lang])`,
    `untaught`, `against_base` (для Llama-2: `own_language_cheaper`, `same_language_dearer_in_the_sibling`,
    `difference`), `sibling_verdict`; для BgGPT-7B — одиниця `same_text` (новий словник +6000 Cyrilics, `per_token`
    лише опис).
  - джерела cache: `cache/support/{qra-7b,leolm-llama2-7b,llama-2-7b,bggpt-7b,bielik-7b,leolm-7b,mistral-7b}.legacy32/windows.csv`;
    weights: новий `weights/wq_da13` (`_read_wq_siblings(model, subdir="weights/wq_da13")` — уже має параметр `subdir`).
    `cache/support` нових моделей не має `tokens_summary.csv`, `tokens_bits` береться з `windows.csv` (`n`).
  - Gейти D-A13: KL спадає з L; для Llama-2 cache WMT24++ NLL-гейт (навчена мова < base); `qra-7b`/`leolm-llama2-7b`
    `gate_taught` 0.90/0.89 (NTREX), `bggpt-7b` 0.845 (NTREX), etc — не друкувати числа при провалі.
  - точні значення для `expected_numbers.json` нижче (§3).
- **D-A14 (`E24_*` Occiglot)**:
  - портувати `bits_da14.py`: `contrast(D,a,b,x,y)=((D[b][x]-D[a][x])+(D[a][y]-D[b][y]))/2`,
    `two_german_models = contrast(GERMAN, SECOND, pol, deu)` (LeoLM−Occiglot? перевірити знак: JSON `two_german_models`
    для Occiglot = −0.1327 NTREX / −0.1594 WMT), `polish_against_occiglot = (D[SECOND][pol]-D[POLISH][pol],
    D[POLISH][deu]-D[SECOND][deu])`, `share_of_the_effect`, `size`, `without_english` (три пари, у т.ч. `two German`),
    `german_gain_beyond_other_languages`, `german_difference`, `german_against_base`, `deltas`, `profile_r`.
  - вхід: `cache/support/{mistral-7b,bielik-7b,leolm-7b,occiglot-7b}.legacy32/windows.csv`; NLL-гейт WMT24++ deu Occiglot < base.
  - **Увага до знака:** у `da14_control.json` `without_english.two German` має `pol=-0.3161/-0.3985`, `deu=-0.0193/-0.0417`;
    `main_8.tex` @c21cf8e3 явно задає конвенцію «loss of one language in Occiglot minus the same in LeoLM»:
    Polish −0.32/−0.40 (= JSON `pol`), German +0.02/+0.04 (= −JSON `deu`), тобто в JSON поле `deu` має інвертований знак.
    У коді пакета й expected треба зафіксувати саме цю конвенцію (або інвертувати `deu` при порівнянні), щоб не було хибного DIFF.

### `section_ab.py` / `section_cd.py` / `section_fg.py`
- `section_ab`: перевірити, що A12 (D-A11) не змінюється (дані `cache/direction_rev` ті самі; наш незалежний
  перерахунок дав 0 розбіжностей із `direction.json`); після виправлення `pool_a_cells` A/B лишаються 19 моделей.
  Нових чисел D-A11 у `expected_numbers.json` додавати не треба (A12_* уже є; верхні межі A12_st_h=0.727 і
  A12_st_d=0.08 у межах tol; фактично 0.726516 і 0.079957).
- `section_cd`: без змін (G1–G12 лишаються; перевірити, що нові дані не потрапили в `pool_sim`/`weights_gguf` старі).
- `section_fg`: без змін.

## 3. `release/expected_numbers.json` — точний список

Заголовок `description`: оновити дату/commit статті (`47dedfca`, 26.12) і перелік закритих рядків (додати Ґ22–Ґ27).
Нові ID пропоную в стилі наявних E/Ge-номерів: `E22_*` (Llama-2), `E23_*` (Llama-2 who pays), `E24_*` (Occiglot),
`E25_*` (BgGPT-7B), `E26_*` (D2 11 пар, якщо не перейменовувати E7), `E27_*` (D-A12 Q4_K_M).

### 3.1. Оновити наявні `E7_*` (D2)
| ID | Було | Стало (за `d2_eleven.json` / `d2_beside.json`) | tol |
|---|---|---|---|
| `E7_nt` | опис «9 pairs», 0.554 | опис «D2 NTREX 11 pairs DiD», **0.526** (0.525978) | 0.003 |
| `E7_nt_lo` | 0.324 | **0.340** (0.340368) | 0.008 |
| `E7_nt_hi` | 0.806 | **0.737** (0.736921) | 0.008 |
| `E7_nt_dr` | 0.324 | **0.311** (0.311239) | 0.003 |
| `E7_nt_n` | 9 | **11** | 0 |
| `E7_wm`, `E7_wm_n` | 0.52, 8 | без змін (перевірено `d2_beside.json`: 0.51616 [0.28363,0.78988], 8) | 0.01/0 |
| `E7_ng`, `E7_ng_n` | 0.79, 4 | **перерахувати**: код дасть 6 non-Gemma пар; у закритому JSON немає — або нове значення з коду, або явний legacy-фільтр 4 пар | 0.01/0 |
| `E7_l_nt` | 0.409 (7 пар) | **перерахувати**: код дасть 9 пар (11−2 Mistral); або legacy 7 | 0.003 |
| `E7_l_wm` | 0.339 (6 пар) | без змін (WMT лишається 8, legacy 6) | 0.003 |
| `E8_nt_v/dr`, `E8_wm_v/dr`, `E8_l_nt`, `E8_l_wm` | 0.207, 0.27, inconclusive | **без змін**; описи лишити «9-pair/8-pair/legacy 7/6» і додати примітку, що для 11 пар чутливість не рахувалась | — |

Якщо волієте зберегти історичний 9-парний `E7_*` (як `nine_pairs_check` у `d2_eleven.json`: did 0.553987
[0.323250,0.805501], drop 0.323993 [0.160536,0.531557]), тоді додайте окремі `E26_*` для 11 пар; але `_d2` зараз
повертає лише 11-парний NTREX, тож для збереження E7 потрібен явний фільтр 9 пар (без Llama-2).

### 3.2. Нові ID (значення з закритих JSON; можна брати point/lo/hi з `results/2026-12-22_support/*.json`)

**D-A13 Llama-2-7B (Qra-7B/LeoLM-Llama2; `da13_cache.json`, `da13_weights.json`) — `E22_*`:**
- `E22_c_nt`: 0.352104 [0.301877, 0.407600], tol 0.003/0.008; `E22_c_nt_pl`: 0.143428 [−0.004902, 0.298531];
  `E22_c_nt_de`: 0.560780 [0.388020, 0.726008]; verdict `“undetermined”` (було «невизначено»);
- `E22_c_wm`: 0.317481 [0.274423, 0.361119], PL 0.267720, DE 0.367243, verdict `“REPEATED”`; (WMT same_text 0.311784 не обов'язково, але можна додати);
- `E22_w_nt`: 0.300162 [0.268047, 0.328983], PL 0.209899, DE 0.390425, verdict `“REPEATED”`;
- `E22_unt_cs`: −0.413454, `..._bg`: −0.410749, `..._uk`: −0.420469, `..._tr`: −0.166688, `..._el`: −0.086592 (усі NTREX, per_token);
- `E22_placebo`: 0.17 і «effect larger by 0.19 [0.10,0.25]» — у `da13_cache.json` НЕМАЄ (це paper-only/звірка core); якщо додаєте в expected, позначте джерело paper, не видавайте за JSON-перевірку.
- `E23_*` (who pays Llama-2, `against_base`): `own_language_cheaper` NTREX −0.056659 [−0.114734,0.015012],
  WMT −0.091120 [−0.140866,−0.043876]; `same_language_dearer_in_the_sibling` NTREX 0.459900 [0.379930,0.529757],
  WMT 0.440821 [0.388761,0.502041]; `against_base.deu` NTREX 0.402979, WMT 0.270638; `against_base.pol` NTREX 0.104718,
  WMT 0.144532. (значення без англійської опори вже в `E22`/JSON.)

**D-A14 Occiglot (`da14_control.json`) — `E24_*`:**
- `E24_n`: 0.875066 [0.805811, 0.952403]; `E24_w`: 0.760367 [0.702396, 0.819760]; `E24_v`: “REPEATED”;
- `E24_two_n`: −0.132692 [−0.176539, −0.086612]; `E24_two_w`: −0.159426 [−0.191323, −0.129974]; `size`: «мало» / `“small”`;
- `E24_share_n`: −0.131670 (13%), `E24_share_w`: −0.173328 (17%);
- `E24_wo_n_pol`: −0.316071 [−0.411753, −0.220154], `..._deu`: −0.019324 [−0.091578, 0.051732];
  `E24_wo_w_pol`: −0.398510 [−0.482904, −0.318337], `..._deu`: −0.041711 [−0.102866, 0.017015] — **узгодити конвенцію знака з paper (+0.02/+0.04 для deu)**;
- додатково, якщо покриваєте всі поля JSON: `polish_against_leolm` NTREX 1.007758 / WMT 0.919793;
  `german_gain_beyond_other_languages` leolm 0.839211/0.814903, occiglot 0.571152/0.495003;
  `german_difference` −0.123672/−0.107729; `german_against_base` leolm 0.407848/0.552149, occiglot 0.284176/0.444420.

**D-A13 BgGPT-7B (`da13_cache.json`, `da13_weights.json`) — `E25_*`:**
- `E25_c_nt_bp` (vs Bielik, same_text mean): 1.206528 [1.135461,1.273554]; `E25_c_nt_bd` (vs LeoLM): 0.874110 [0.812701,0.941092];
- `E25_c_wm_bp`: 1.184659 [1.135156,1.231612]; `E25_c_wm_bd`: 0.809820 [0.741415,0.880354];
- `E25_w_bp`: 1.160151 [1.110839,1.208485]; `E25_w_bd`: 0.800306 [0.747539,0.854809];
- `E25_tok_nt`: 0.283986, `E25_tok_wm`: 0.309603 (Bulgarian token part); `E25_v`: `“consistent”` (було «узгоджується»);
- опційно per_token: `ntrex bul/pol` mean 1.077530 / `bul/deu` 0.731795; `wmt bul/pol` 1.019588 / `bul/deu` 0.601776.

**D-A12 Q4_K_M siblings (`da12_q4km.json`) — `E27_*`:**
- `E27_4b`: 0.174531 [0.148046,0.202052]; `E27_9b`: 0.413535 [0.366837,0.458426]; `E27_7b`: 0.846381 [0.791849,0.903010];
  `verdict`: `“REPEATED”` all three; `E27_4b_n=3` (or pairs);
- per-language (first/second): `4b` UK 0.182057 / BG 0.167006; `9b` UK 0.426185 / BG 0.400885; `7b` PL 1.280864 / DE 0.411897;
- `E27_4b_pl`, `..._9b_pl`, `..._7b_pl`: placebo_max 0.028236, 0.083982, 0.308814; (у таблиці 0.03/0.08/0.31);
- `bpw`: 5.117417, 4.979994, 4.824039; `any_clipped=false`;
- `E27_7b_af_pol`: 0.959409 [0.889957,1.027339], `..._deu`: 0.733353; `E27_4b_af_uk`: 0.189666, `..._bg`: 0.159397;
  `E27_9b_af_uk`: 0.402424, `..._bg`: 0.424647; `E27_7b_w23`: 0.836236 [0.704612,0.976801];
  `E27_7b_unt_uk`: −0.178553, `..._tr`: 0.439076;
- **не в JSON, лише paper (`recount_da12.py`):** різниці проти сітки 0.04 [0.01,0.07], 0.06 [0.02,0.09],
  0.15 [0.11,0.19] (цих полів у `da12_q4km.json` немає; або окремо позначити як paper-only, або не додавати в expected
  без реалізації тієї ж формули в пакеті).

## 4. `release/pkg_src/README.md`, `BRIEF.md`, `expected_numbers.json`, `MANIFEST`, docs

- README:
  - перший абзац: «all three sibling pairs 4B/9B/7B, updated 9-pair D2» → чотири пари (4B, 9B, Mistral-7B, Llama-2-7B),
    D-A13 (Llama-2 + BgGPT-7B), D-A14 (Occiglot), D2 11 пар NTREX / 8 WMT24++, справжній Q4_K_M (D-A12);
  - Layout: `data/cache/support/` додати нові моделі (Llama-2/Qra-7b/LeoLM-Llama2/BgGPT-7B/Occiglot), додати
    `data/weights/gguf_da12/` і `data/weights/wq_da13/`; `What Is Not Bundled` — згадати, якщо `meta_bul.json` не
    включається, і що нові дані — лише числові суми, без тексту/`.ids`/ваг;
  - Quick Start runtime/розмір перевірити після додавання (~+2 MiB, час трохи більший); кількість перевірок у
    `expected_numbers.json` зросте (було 271 ID; перевірити новий підрахунок, не обіцяти старі 270/271);
  - прибрати «updated 9-pair D2» у `DATA_AND_MODEL_LICENSES.md` note → 11-pair/8-pair; додати нові моделі:
    * `OPI-PG/Qra-7b` @ `638ecc88465b01129541b97df38a6467c256d963`, 6.74B, adapted sibling (PL), `llama2`;
    * `LeoLM/leo-hessianai-7b` @ `88c5ac07006ea8f1b5d10aa4f03f0d624dd27e56`, params not in metadata, adapted sibling (DE), `llama2 (card text)`;
    * `INSAIT-Institute/BgGPT-7B-Instruct-v0.2` @ `27d7711b0afb0aa2d5edb6a0b5780aff371b662a`, 7.29B, adapted (BG, changed tokenizer), `apache-2.0`;
    * `occiglot/occiglot-7b-de-en` @ `38ade6647746e49e5ac9c1075dda757f19bdb5f0`, adapted (DE control), **ліцензію взяти з картки й внести (в ADAPT_PAIRS її немає)**;
    * `NousResearch/Llama-2-7b-hf` @ `8efe6c9b93655b934e27bd9981e3ec13e55aee9d` (база Llama-2, `llama2`);
    * нотатка про Llama: Llama-2/Qra/LeoLM теж через unsloth/інші дзеркала (перевірити, що ревізії збігаються з meta);
    * додати корпуси WMT18/WMT20/WMT23 (SacreBLEU test sets, research use; використовуються в `cache/direction_rev` D-A11; у v6 вже в пакеті, але в таблиці ліцензій їх немає).
  - `BRIEF.md`: оновити запис v7 (commit list, counts, 11-pair D2, D-A12/A13/A14, нові розміри); це внутрішній документ, не в пакеті.
- `MANIFEST.json` (генерує `build.py`): `datasets` стануть 20; `data_files` зростуть на 10 (support) + 42 (gguf_da12) + 29 (wq_da13) = +81 файл (якщо не включати 2 `meta_bul.json`);
  `windows_csv_gzip` лишається `true`; перевірити, що нові CSV стиснуто детерміновано (`filename=""`, `mtime=0`) — це робить `build.py`.

## 5. Анонімність і безпека даних (перевірити перед v7)

- `build.py` `export_tree` санітизує `.json`: для нових `meta.json` (`qra-7b`, `leolm-llama2-7b`, `llama-2-7b`, `bggpt-7b`,
  `occiglot-7b`, `gguf_da12/*`, `wq_da13/*`) переконатися, що drop_keys `("source","dataset_slug","work_dir","host","hostname")`
  достатньо; у `meta.json` лишаються `repo`/`revision`/`info`/`args` — це баре ідентифікатори моделей, не URL; `info.gpus`
  = `NVIDIA L4`/`NVIDIA A100-SXM4-40GB` (не хост); перевірити `check_anonymity.py` на новому пакеті (він також ловить
  local hostname, власні commit hashes, `/home/...`, branch refs, `.ids` тощо).
- `meta/pairs.csv`, `ADAPT_PAIRS.csv`, `LANG_SUPPORT.csv` фільтруються білим списком колонок у `build.py`; нові рядки
  Llama-2/Qra/BgGPT уже там; `url`/`note`/`quote` відкидаються — перевірити, що `base_open_mirror`/`adapted_repo` не
  містять заборонених URL (вони баре `org/repo`).
- `gguf_da12` CSV: лише `scheme,window,n,kl_sum,nfp,nq,top1` — тексту/токенів немає; `wq_da13` — лише числові суми;
  `cache/support` нових — лише `windows.csv` + `meta.json`; `.ids`/`.npz`/тексту немає. Перевірити `check_anonymity.py`
  `is_data` евристику на нових CSV (рядки короткі, не спрацює хибно).
- Архів: `build.py --archive` використовує USTAR, uid/gid=0, mtime=0, gzip mtime=0; після додавання даних перевірити
  unpacked/archive < 50 MiB і `check_anonymity.py --selftest` (19/19) + повний прогін `reproduce.py` офлайн.
- Не комітити в `release/` нічого з D-A9/16/17/18/19/20/21; v7 має містити лише закриті D-A11/A12/A13/A14/D2-11
  та попередні G1–G19/A1–A13.
