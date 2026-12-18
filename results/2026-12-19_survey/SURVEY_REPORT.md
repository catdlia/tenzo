# E12: Огляд моделей і квантизації KV у справжньому llama.cpp та крос-валідація E11

Гілка: `agent2/2026-12-19-survey` (база: `claude/2026-12-19-realkv@ab4a538`), worktree `/home/illia/CLionProjects/tenzo-survey`.
План E12: [PLAN.md](PLAN.md) · План E11: [PLAN_E11.md](PLAN_E11.md).

## 0. Стан блоків (оновлюється після кожного блоку)

| Блок | Стан | Примітка |
|---|---|---|
| Блок 0: worktree, токенізатори, `ids/` | **виконано** | 8 токенізаторів + 4 контрольні перевірки; `lapa` скорочує UK-токени в 1.560× (6196 проти 9665 у `gemma3`) |
| Блок 1: попередня реєстрація (`PLAN.md`, `PLAN_E11.md`), інструментарій, тест `analyze_e11.py` | **виконано** | закомічено до будь-яких даних сітки; синтетичні тести E11 пройшли |
| Блок 2: TPU feasibility probe | очікує | ≤ 1 TPU-год |
| Блок 3: фаза (а), пріоритети 1–4 (`Qwen3-8B-Base`, `Llama-3.1-8B`, `Mistral-7B-v0.3`, `OLMo-2-1124-7B`) | **частково (3/4, `core1b` для Llama-3.1)** | `core1` завершив `qwen3-8b-base`, `mistral-7b-v0.3`, `olmo-2-1124-7b` (`Q8_0` і `Q4_K_M`, 48 рядків); `llama-3.1-8b` зупинився на V1 до A1 (`clean_spaces`), перенесено у `core1b` + діагностика Qwen3 V2 |
| Блок 4: фаза (а), пріоритети 5–7 (`Gemma-3-12B-IT`, `MamayLM-Gemma-3-12B-IT-v1.0`, `Lapa v0.1.2`) | очікує | T4×2 |
| Блок 5: фаза (а), Spectra (`TriLM`/`FloatLM` 1.5B, 2.4B; CUDA + CPU `TQ2_0`) + `EuroLLM-9B-Instruct` | очікує | CUDA + CPU-ядро |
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
- **Зупинився на V1 до поправки A1 (перенесено у `core1b`):**
  - `llama-3.1-8b` (`unsloth/Meta-Llama-3.1-8B`, 4/4 LFS SHA-256 пройшли): `n_vocab=128256` збігається, `ids_file_equals_hf_encode=32/32`, `tokenize_equal_windows=32/32` (0 розбіжностей), але `detok_exact=31/32` через `clean_spaces=true` на вікні 5 (`" ."`).

## 3. Таблиця та вердикти P12a–P12f

Повна таблиця (наразі 48 рядків, 6 прогонів): [table_survey.md](table_survey.md) · CSV: [table_survey.csv](table_survey.csv) · Рисунок: [fig_survey_R_vs_rel_en.png](fig_survey_R_vs_rel_en.png).

Попередні часткові вердикти (неповна вибірка — доповниться після `core1b`, `core2`, `core3`, `spectra-tq`):
- **P12a (QK-norm, `Q8_0`, FLORES-32, K=`q4_0`):**
  - `olmo-2-1124-7b`: `q4_0/f16` `rel_EN = +0.07% [-0.08, +0.22]`, `q4_0/q4_0` `+0.24% [+0.05, +0.44]` → `confirmed`.
  - `qwen3-8b-base`: `q4_0/f16` `rel_EN = +0.67% [-0.31, +1.67]`, `q4_0/q4_0` `+0.05% [-0.66, +0.73]` → `confirmed` (без колапсу; базова PPL=30.71 передана на HF-перевірку у `core1b`).
- **P12b (без bias, без QK-norm, `Q8_0`, FLORES-32, K=`q4_0`):**
  - `mistral-7b-v0.3`: `q4_0/f16` `rel_EN = +0.09% [-0.03, +0.22]`, `q4_0/q4_0` `+0.20% [+0.03, +0.37]` → `confirmed`.
- **P12c (`q8_0/q8_0`):** `mistral-7b-v0.3` `R = +0.04 [-0.01, +0.08]` pp (`confirmed`), `olmo-2-1124-7b` `+0.00 [-0.04, +0.05]` pp (`confirmed`), `qwen3-8b-base` `-0.17 [-0.48, +0.08]` pp (`inconclusive`).
- **P12d (`rel_EN >= 1%`):** 3 клітинки (`qwen3-8b-base` у `q4_k_m`): `q4_0/q4_0` `rel_EN=+1.38%`, `R=+1.07 [-0.42, +2.63]` pp (`inconclusive`), `q4_0/f16` `+0.78 [-0.49, +2.15]` pp (`inconclusive`), `q4_0/q8_0` `+0.97 [-0.22, +2.31]` pp (`inconclusive`).
- **P12e (ваги × кеш, `q4_0/q4_0`):** усі 3 моделі `inconclusive` (`ΔR`: `mistral` `+0.10 [-0.11, +0.33]`, `olmo-2` `+0.06 [-0.22, +0.33]`, `qwen3` `-0.43 [-1.86, +0.98]`).
- **Стійкість (stability_checks):** 3/3 клітинки з `rel_EN >= 1%` мають `R > 0` (`n_R_ci_gt_0 = 0`, `n_R_ci_lt_0 = 0`).

## 4. Витрата GPU/TPU-годин

| Ядро | Тип | Статус | Тривалість | GPU-год | TPU-год |
|---|---|---|---:|---:|---:|
| `catdlia/tenzo-survey-core1` | CUDA T4×2 | завершено (3/4; GPU1 pre-A1 V1) | 4387.9 с | 1.22 | 0.00 |
| `catdlia/tenzo-survey-spectra-tq` v3 | CPU | виконується | — | 0.00 | 0.00 |
| `catdlia/tenzo-survey-tpu-probe` | TPU v5e-8 | у черзі з 20:20 EET | — | 0.00 | 0.00 |

**Разом використано:** 1.22 / 15.00 GPU-год, 0.00 / 1.00 TPU-год.

## 5. Decision log

1. Замість редагування спільних файлів T53 створено окремі копії (`llamacpp_score_survey.cpp`, `llamacpp_quant_survey.cpp`, `llamacpp_tok_survey.cpp`, `survey_v1_tokens.py`, `kaggle_push_survey.py`, `kaggle_survey_run.py`, `analyze_survey.py`, `survey_make_ids.py`, `survey_md_tables.py`, `plot_survey.py`).
2. `ggml-cuda` у `llama.cpp v1.2.0` (`7b923e6`) не містить ядер `MUL_MAT` для `GGML_TYPE_TQ2_0` / `TQ1_0`, тому тернарні `TriLM` у `TQ2_0` (разом із контрольними `Q8_0` CPU) проганяються в окремому CPU-ядрі Kaggle (0 GPU-год), тоді як CUDA-пара `TriLM Q8_0` проти `FloatLM Q8_0` іде на T4.
3. Ревізії, розміри й хеші всіх шардів та GGUF фіксуватимуться у `meta.json` і цьому звіті після кожного ядра.
4. **Поправка A1 (`4fd37ba`, до даних `spectra-tq` v3 і `core1b`):** у `llama.cpp v1.2.0` (`src/llama-vocab.cpp`) BPE-словники (`gpt-2`/`default`, `llama3`, `olmo`) типово вмикають `clean_spaces=true`, що видаляє пробіл перед `[?!.,]` у `llama_detokenize()` (вікно 5 EN/UK у FLORES-32 містить `" ."`), хоча `llama_tokenize()` і таблиця токенів 32/32 збігаються з HF. Додано режим `--mode detok_raw` (`llama_token_to_piece` без `clean_spaces`) у `llamacpp_tok_survey.cpp` та `survey_v1_tokens.py`.
5. **Діагностичний прапорець на `qwen3-8b-base`:** незважаючи на проходження V1/V2-lite, базова EN PPL становить `30.71` (`pos 1` NLL = `12.74` nat) проти `15.77` у Qwen2.5-7B, а `Q8_0 f16/q4_0` дає `-0.52%`. До фіксації фінальних тверджень щодо `qwen3-8b-base` до `core1b` додано легку перевірку `hf_v2_probe` (HF PyTorch `bf16` з BOS і без BOS, GGUF `--outtype bf16`, CPU/CUDA).

## 6. Що не можна заявляти

- Числа моделі, для якої V1 або V2-lite не пройшла.
- Вердикти поза закоміченими правилами, на неповних даних або на per-window порівняннях.
- Причинність «bias у QKV → колапс» лише з цього огляду: це кореляція по кількох моделях; механізм перевіряє E6 (Colab-агент).
- Будь-що про задачі — тут лише NLL.
