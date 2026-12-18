# E12: Огляд моделей і квантизації KV у справжньому llama.cpp та крос-валідація E11

Гілка: `agent2/2026-12-19-survey` (база: `claude/2026-12-19-realkv@ab4a538`), worktree `/home/illia/CLionProjects/tenzo-survey`.
План E12: [PLAN.md](PLAN.md) · План E11: [PLAN_E11.md](PLAN_E11.md).

## 0. Стан блоків (оновлюється після кожного блоку)

| Блок | Стан | Примітка |
|---|---|---|
| Блок 0: worktree, токенізатори, `ids/` | **виконано** | 8 токенізаторів + 4 контрольні перевірки; `lapa` скорочує UK-токени в 1.560× (6196 проти 9665 у `gemma3`) |
| Блок 1: попередня реєстрація (`PLAN.md`, `PLAN_E11.md`), інструментарій, тест `analyze_e11.py` | **виконано** | закомічено до будь-яких даних сітки; синтетичні тести E11 пройшли |
| Блок 2: TPU feasibility probe | очікує | ≤ 1 TPU-год |
| Блок 3: фаза (а), пріоритети 1–4 (`Qwen3-8B-Base`, `Llama-3.1-8B`, `Mistral-7B-v0.3`, `OLMo-2-1124-7B`) | **виконано** | `core1` (`qwen3`, `mistral`, `olmo2`) + `core1b` (`llama-3.1-8b` під A1 + `hf_v2_probe` на Qwen3); 64 рядки; виявлено артефакт BOS=`151643` на Qwen3 (див. поправку A2) |
| Блок 4: фаза (а), пріоритети 5–7 (`Gemma-3-12B-IT`, `MamayLM-Gemma-3-12B-IT-v1.0`, `Lapa v0.1.2`) | **частково (2/3, V2-lite fail на Lapa)** | `core2` (1.795 GPU-год): `gemma-3-12b-it` і `mamaylm-gemma-3-12b-it-v1.0` пройшли V1+V2-lite на 1×T4; `lapa-v0.1.2-instruct` не пройшов V2-lite (`Q8_0` EN PPL `75.56`, UK `779.63`), скори виключено, додано `hf_v2_probe` у `core3` |
| Блок 5: фаза (а), Spectra (`TriLM`/`FloatLM` 1.5B, 2.4B; CUDA + CPU `TQ2_0`) + `EuroLLM-9B-Instruct` + `Qwen3-nobos` | виконується | `spectra-tq` v3 (CPU) виконується; `core3` (T4×2) запускається |
| Блок 6: фаза (в), багатомовний зріз `flores11` (6 мов, Q8_0) | очікує | T4×2 |
| Блок 7: фаза (б), краї ваг (`F16` `split_mode=layer` і `Q3_K_M`) | очікує | T4×2 |
| Блок 8: попередній прогін E11 та фіналізація | очікує | із позначкою «неповні дані» |

## 1. Реєстр моделей і верифікація джерел (HF API `?blobs=true`)

- `utter-project/EuroLLM-9B` (base): `gated=auto`, неgated копії safetensors на HF не знайдено → **виключено** згідно з правилом.
- `utter-project/EuroLLM-9B-Instruct`: `gated=auto`, знайдено точне дзеркало `adamo1139/EuroLLM-9B-Instruct-ungated` (**4/4 шардів safetensors збігаються за LFS SHA-256**).
- `meta-llama/Llama-3.1-8B`: `gated=manual`, дзеркало `unsloth/Meta-Llama-3.1-8B` (**4/4 шардів safetensors збігаються за LFS SHA-256**).
- `google/gemma-3-12b-it`: `gated=manual`, дзеркало `unsloth/gemma-3-12b-it` (**5/5 шардів safetensors збігаються за LFS SHA-256**).
- `mistralai/Mistral-7B-v0.3`: прямий доступ (`ungated`), у завантаженні виключено дублікат `consolidated.safetensors`.
- `INSAIT-Institute/MamayLM-Gemma-3-12B-IT-v1.0`: `tokenizer.json` має ідентичний SHA-256 до `unsloth/gemma-3-12b-it` (`4667f2089529...`).
- `lapa-llm/lapa-v0.1.2-instruct`: адаптований український токенізатор — на FLORES-32 EN ідентичний до `gemma3` (`5891` токен), а UK зменшується з `9665` до `6196` токенів (`φ_UK = 1.052` проти `1.641`, у **1.560×** менше токенів).
- Усі вікна `flores11` для всіх 6 мов (`en, uk, bg, pl, cs, de`) мають `max_scored <= 813` (без обрізання, повністю вміщуються у контекст кожної моделі).

## 2. Валідація (буде доповнено після кожного ядра)

### `catdlia/tenzo-survey-core1` (T4×2, 4387.9 с = 1.219 GPU-сеансових год, коміт `7c34012`)

- **Пройшли V1 і V2-lite (прийнято у `scores/` і `meta.json`):**
  - `qwen3-8b-base` (`Qwen/Qwen3-8B-Base`, `49e3418fbbbc`): V1 `32/32` (`n_vocab=151936`, `detok=32/32`, `tokenize=32/32`). V2-lite `Q8_0`: `passed=True`, EN PPL `30.71` (`nll=20390.3`, 5954 ток), UK PPL `7.59` (`nll=30579.0`, 15089 ток), детермінізм `max_abs_dlp=0.0`, `kv=['CUDA0']`, `splits=[2]`, `fa=8`. V2-lite `Q4_K_M`: `passed=True`, EN PPL `31.34`, UK PPL `7.93`, `max_abs_dlp=0.0`.
  - `mistral-7b-v0.3` (`mistralai/Mistral-7B-v0.3`, `caa1feb0e54d`, без `consolidated.safetensors`): V1 `32/32` (`n_vocab=32768`, `detok=32/32`, `tokenize=32/32`). V2-lite `Q8_0`: `passed=True`, EN PPL `10.63` (`nll=15438.8`, 6532 ток), UK PPL `5.43` (`nll=21552.6`, 12734 ток), `max_abs_dlp=0.0`, `kv=['CUDA0']`, `splits=[2]`, `fa=8`. V2-lite `Q4_K_M`: `passed=True`, EN PPL `10.74`, UK PPL `5.50`, `max_abs_dlp=0.0`.
  - `olmo-2-1124-7b` (`allenai/OLMo-2-1124-7B`, `7df9a82518af`): V1 `32/32` (`n_vocab=100352`, `detok=32/32`, `tokenize=32/32`). V2-lite `Q8_0`: `passed=True`, EN PPL `15.61` (`nll=15979.8`, 5815 ток), UK PPL `7.76` (`nll=35888.3`, 17514 ток), `max_abs_dlp=0.0`, `kv=['CUDA0']`, `splits=[2]`, `fa=8`. V2-lite `Q4_K_M`: `passed=True`, EN PPL `15.76`, UK PPL `7.97`, `max_abs_dlp=0.0`.
- **Зупинився на V1 до поправки A1 (перенесено й завершено у `core1b`):**
  - `llama-3.1-8b` зупинявся на старому `realkv_v1_tokens.py` (`detok_exact=31/32` через `clean_spaces=true` на вікні 5 `" ."`, тоді як `tokenize_equal_windows=32/32`).

### `catdlia/tenzo-survey-core1b` (T4×2, 2070.7 с = 0.575 GPU-сеансових год, коміт `df0f04f`)

- **`llama-3.1-8b` (`unsloth/Meta-Llama-3.1-8B`, дзеркало `meta-llama/Llama-3.1-8B`, 4/4 LFS SHA-256 пройшли):**
  - V1 (поправка A1 `survey_v1_tokens.py`): `n_vocab=128256` (`vocab_rows` збігається), `ids_file_equals_hf_encode=32/32`, `detok_raw_exact=32/32`, `tokenize_equal_windows=32/32` (`detok_exact=31/32` через очікуваний `clean_spaces`), `v1_passed=True`.
  - V2-lite `Q8_0`: `passed=True`, EN PPL `14.29`, UK PPL `9.01`, детермінізм `max_abs_dlp=0.0`, `kv=['CUDA0']`, `splits=[2]`, `fa=8`.
  - V2-lite `Q4_K_M`: `passed=True`, EN PPL `14.47`, UK PPL `9.29`, `max_abs_dlp=0.0`, `kv=['CUDA0']`, `splits=[2]`, `fa=8`.
- **Діагностичний зонд `hf_v2_probe_qwen3-8b-base.json` (`Qwen/Qwen3-8B-Base`, вікна 0–1, HF `bfloat16` проти `--outtype bf16`/`f16` `llama.cpp`):**
  - Паритет рушія підтверджено: з BOS=`151643` `llama.cpp` CUDA (`f16` або `bf16` → `Q8_0`) дає EN `1271.41` проти HF `1278.68` (`0.99432`), UK `1806.35`/`1807.31` проти HF `1794.50` (`1.00660`/`1.00714`); CPU `Q8_0` дає EN `1265.40`, UK `1807.45`; без BOS `llama.cpp` CUDA дає EN `973.12` проти HF `975.12` (`0.99794`), UK `1367.68` проти HF `1368.06` (`0.99972`).
  - Підтверджено артефакт BOS=`151643` (`<|endoftext|>`, попри `add_bos_token=false` у `tokenizer_config.json`): додавання `151643` псує перші позиції навіть у чистому HF PyTorch `bfloat16` (EN PPL вікон 0–1 підскакує з `20.28` без BOS до `50.52` із BOS, UK — з `4.81` до `7.81`). Через це в `PLAN.md` внесено **поправку A2** (до даних `qwen3-8b-base-nobos`, `ml1`, `edge1`): основний прогін `qwen3-8b-base` зберігається як V2-верифікований, а чистий прогін `qwen3-8b-base-nobos` (`bos=-1`) додається у `core3` та використовується у `ml1` і `edge1`.

### `catdlia/tenzo-survey-core2` (T4×2, 6463.5 с = 1.795 GPU-сеансових год, коміт `71f6c7a`)

- **Пройшли V1 і V2-lite (прийнято у `scores/` і `meta.json`; 1×T4 `CUDA0`, 2-GPU fallback не знадобився):**
  - `gemma-3-12b-it` (`unsloth/gemma-3-12b-it`, дзеркало `google/gemma-3-12b-it`, 5/5 LFS SHA-256 пройшли): V1 `32/32` (`n_vocab=262208`, `detok_raw=32/32`, `tokenize=32/32`). V2-lite `Q8_0`: `passed=True`, EN PPL `21.92`, UK PPL `10.98`, `max_abs_dlp=0.0`, `kv=['CUDA0']`, `splits=[2]`. V2-lite `Q4_K_M`: `passed=True`, EN PPL `22.11`, UK PPL `10.97`, `max_abs_dlp=0.0`.
  - `mamaylm-gemma-3-12b-it-v1.0` (`INSAIT-Institute/MamayLM-Gemma-3-12B-IT-v1.0`): V1 `32/32` (`n_vocab=262208`, `detok_raw=32/32`, `tokenize=32/32`). V2-lite `Q8_0`: `passed=True`, EN PPL `14.63`, UK PPL `7.15`, `max_abs_dlp=0.0`, `kv=['CUDA0']`, `splits=[2]`. V2-lite `Q4_K_M`: `passed=True`, EN PPL `14.79`, UK PPL `7.26`, `max_abs_dlp=0.0`.
  - *(Примітка до логів `core2`: `fa_enabled_count=7` замість `8` у JSON є суто наслідком обрізання `trim_log` на 500 рядках через 48 шарів Gemma-3; в усіх 8/8 score-файлах заголовок фіксує `fa=1`. У `kaggle_survey_run.py` ліміт `trim_log` збільшено до 1500 рядків.)*
- **Не пройшов V2-lite (скори НЕ прийнято, збережено лише `validation/` для аудиту):**
  - `lapa-v0.1.2-instruct` (`lapa-llm/lapa-v0.1.2-instruct`): V1 `detok_raw=32/32` і `ids_eq=32/32` (`v1_passed=True`, при `llama_tokenize` EN `32/32`, UK `0/32`), але V2-lite **FAILED**: `Q8_0` EN PPL `75.56` (> 50), UK PPL `779.63` (> 500); `Q4_K_M` EN PPL `70.86`, UK PPL `936.24` (`CUDA0`, `splits=[2]`, `max_abs_dlp=0.0`). Для діагностики (`f16` GGUF overflow чи поведінка самої HF-моделі) до `core3` додано `hf_v2_probe` на `lapa-llm/lapa-v0.1.2-instruct`.

## 3. Таблиця та вердикти P12a–P12f

Повна таблиця (наразі 96 рядків, 12 прогонів): [table_survey.md](table_survey.md) · CSV: [table_survey.csv](table_survey.csv) · Рисунок: [fig_survey_R_vs_rel_en.png](fig_survey_R_vs_rel_en.png).

Попередні часткові вердикти (неповна вибірка — доповниться після `core3`, `spectra-tq`, `ml*`, `edge*`):
- **P12a (QK-norm, `Q8_0`, FLORES-32, K=`q4_0`):**
  - `gemma-3-12b-it`: `q4_0/f16` `rel_EN = -0.38% [-0.60, -0.16]`, `q4_0/q4_0` `-0.27% [-0.52, -0.01]` → `confirmed`.
  - `mamaylm-gemma-3-12b-it-v1.0`: `q4_0/f16` `rel_EN = -0.08% [-0.30, +0.14]`, `q4_0/q4_0` `+0.06% [-0.14, +0.26]` → `confirmed`.
  - `olmo-2-1124-7b`: `q4_0/f16` `rel_EN = +0.07% [-0.08, +0.22]`, `q4_0/q4_0` `+0.24% [+0.05, +0.44]` → `confirmed`.
  - `qwen3-8b-base` (`bos=151643`): `q4_0/f16` `rel_EN = +0.67% [-0.31, +1.67]`, `q4_0/q4_0` `+0.05% [-0.66, +0.73]` → `confirmed` (додатковий чистий прогін `qwen3-8b-base-nobos` у `core3`).
- **P12b (без bias, без QK-norm, `Q8_0`, FLORES-32, K=`q4_0`):**
  - `llama-3.1-8b`: `q4_0/f16` `rel_EN = +0.19% [-0.01, +0.39]`, `q4_0/q4_0` `+0.26% [+0.04, +0.48]` → `confirmed`.
  - `mistral-7b-v0.3`: `q4_0/f16` `rel_EN = +0.09% [-0.03, +0.22]`, `q4_0/q4_0` `+0.20% [+0.03, +0.37]` → `confirmed`.
- **P12c (`q8_0/q8_0`):** `gemma-3-12b-it` `R = +0.03 [-0.07, +0.13]` pp (`confirmed`), `mamaylm-gemma-3-12b-it-v1.0` `-0.03 [-0.08, +0.02]` pp (`confirmed`), `llama-3.1-8b` `-0.07 [-0.15, -0.00]` pp (`confirmed`), `mistral-7b-v0.3` `+0.04 [-0.01, +0.08]` pp (`confirmed`), `olmo-2-1124-7b` `+0.00 [-0.04, +0.05]` pp (`confirmed`), `qwen3-8b-base` `-0.17 [-0.48, +0.08]` pp (`inconclusive`).
- **P12d (`rel_EN >= 1%`):** 3 клітинки (`qwen3-8b-base` у `q4_k_m`): `q4_0/q4_0` `rel_EN=+1.38%`, `R=+1.07 [-0.42, +2.63]` pp (`inconclusive`), `q4_0/f16` `+0.78 [-0.49, +2.15]` pp (`inconclusive`), `q4_0/q8_0` `+0.97 [-0.22, +2.31]` pp (`inconclusive`).
- **P12e (ваги × кеш, `q4_0/q4_0`):** усі 6 моделей `inconclusive` (`ΔR`: `gemma-3` `+0.43 [-0.13, +0.99]`, `mamaylm` `-0.17 [-0.54, +0.20]`, `llama-3.1` `+0.13 [-0.19, +0.45]`, `mistral` `+0.10 [-0.11, +0.33]`, `olmo-2` `+0.06 [-0.22, +0.33]`, `qwen3` `-0.43 [-1.86, +0.98]`).
- **Трійка Gemma-3-12B (описово, `q4_0/q4_0`, шкода ≈ 0; Lapa очікує діагностики):**
  - `gemma-3-12b-it` (`Q8_0`): `φ_UK=1.641`, `κ_UK=1.273`, `rel_EN=-0.27%`, `rel_UK=-0.51%`, `R=-0.24 [-0.67, +0.23]` pp; (`Q4_K_M`: `R=+0.19 [-0.16, +0.55]` pp).
  - `mamaylm-gemma-3-12b-it-v1.0` (`Q8_0`): `φ_UK=1.641`, `κ_UK=1.203`, `rel_EN=+0.06%`, `rel_UK=+0.45%`, `R=+0.39 [+0.14, +0.66]` pp; (`Q4_K_M`: `R=+0.22 [-0.04, +0.48]` pp).
- **Стійкість (stability_checks):** 3/3 клітинки з `rel_EN >= 1%` мають `R > 0` (`n_R_ci_gt_0 = 0`, `n_R_ci_lt_0 = 0`).

## 4. Витрата GPU/TPU-годин

| Ядро | Тип | Статус | Тривалість | GPU-год | TPU-год |
|---|---|---|---:|---:|---:|
| `catdlia/tenzo-survey-core1` | CUDA T4×2 | завершено (3/4; GPU1 pre-A1 V1) | 4387.9 с | 1.22 | 0.00 |
| `catdlia/tenzo-survey-core1b` | CUDA T4×2 | завершено (`llama-3.1-8b` + `hf_v2_probe`) | 2070.7 с | 0.58 | 0.00 |
| `catdlia/tenzo-survey-core2` | CUDA T4×2 | завершено (`gemma-3`, `mamaylm`; `lapa` V2-fail) | 6463.5 с | 1.80 | 0.00 |
| `catdlia/tenzo-survey-core3` | CUDA T4×2 | запускається (`Spectra`+`EuroLLM`+`Qwen3-nobos`+Lapa probe) | — | — | 0.00 |
| `catdlia/tenzo-survey-spectra-tq` v3 | CPU | виконується | — | 0.00 | 0.00 |
| `catdlia/tenzo-survey-tpu-probe` | TPU v5e-8 | у черзі з 20:20 EET | — | 0.00 | 0.00 |

**Разом використано:** 3.59 / 15.00 GPU-год, 0.00 / 1.00 TPU-год.

## 5. Decision log

1. Замість редагування спільних файлів T53 створено окремі копії (`llamacpp_score_survey.cpp`, `llamacpp_quant_survey.cpp`, `llamacpp_tok_survey.cpp`, `survey_v1_tokens.py`, `kaggle_push_survey.py`, `kaggle_survey_run.py`, `analyze_survey.py`, `survey_make_ids.py`, `survey_md_tables.py`, `plot_survey.py`).
2. `ggml-cuda` у `llama.cpp v1.2.0` (`7b923e6`) не містить ядер `MUL_MAT` для `GGML_TYPE_TQ2_0` / `TQ1_0`, тому тернарні `TriLM` у `TQ2_0` (разом із контрольними `Q8_0` CPU) проганяються в окремому CPU-ядрі Kaggle (0 GPU-год), тоді як CUDA-пара `TriLM Q8_0` проти `FloatLM Q8_0` іде на T4.
3. Ревізії, розміри й хеші всіх шардів та GGUF фіксуватимуться у `meta.json` і цьому звіті після кожного ядра.
4. **Поправка A1 (`4fd37ba`, до даних `spectra-tq` v3 і `core1b`):** у `llama.cpp v1.2.0` (`src/llama-vocab.cpp`) BPE-словники (`gpt-2`/`default`, `llama3`, `olmo`) типово вмикають `clean_spaces=true`, що видаляє пробіл перед `[?!.,]` у `llama_detokenize()` (вікно 5 EN/UK у FLORES-32 містить `" ."`), хоча `llama_tokenize()` і таблиця токенів 32/32 збігаються з HF. Додано режим `--mode detok_raw` (`llama_token_to_piece` без `clean_spaces`) у `llamacpp_tok_survey.cpp` та `survey_v1_tokens.py`.
5. **Діагностичний прапорець і поправка A2 (до даних `qwen3-8b-base-nobos`, `ml1`, `edge1`):** `hf_v2_probe` підтвердив точну відповідність `llama.cpp` до HF PyTorch `bfloat16` (`ratio = 0.994–1.007` із BOS і `0.998–1.000` без BOS) та довів, що артефакт EN PPL=`30.71` спричинений саме примусовим префіксом `<|endoftext|>` (`151643`, попри `add_bos_token=false`). Збережено `qwen3-8b-base` (`core1`), а для чистої оцінки додано `qwen3-8b-base-nobos` (`bos=-1`) у `core3`, `ml1` та `edge1`.
6. **Відмова V2-lite на `lapa-v0.1.2-instruct` (`core2`):** попри успішний V1 (`detok_raw=32/32`), модель видала EN PPL=`75.56` і UK PPL=`779.63` (скори виключено з корпусу). До `core3` додано `hf_v2_probe` (через `AutoModelForImageTextToText` та `--outtype bf16`) для з'ясування причини перед рішенням щодо `lapa` / `lapa-12b-pt` у Блоках 6–7; також ліміт `trim_log` піднято з 500 до 1500 рядків для 48-шарових моделей.

## 6. Що не можна заявляти

- Числа моделі, для якої V1 або V2-lite не пройшла.
- Вердикти поза закоміченими правилами, на неповних даних або на per-window порівняннях.
- Причинність «bias у QKV → колапс» лише з цього огляду: це кореляція по кількох моделях; механізм перевіряє E6 (Colab-агент).
- Будь-що про задачі — тут лише NLL.
