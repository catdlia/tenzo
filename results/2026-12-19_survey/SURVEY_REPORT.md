# E12: Огляд моделей і квантизації KV у справжньому llama.cpp та крос-валідація E11

Гілка: `agent2/2026-12-19-survey` (база: `claude/2026-12-19-realkv@ab4a538`), worktree `/home/illia/CLionProjects/tenzo-survey`.
План E12: [PLAN.md](PLAN.md) · План E11: [PLAN_E11.md](PLAN_E11.md).

## 0. Стан блоків (оновлюється після кожного блоку)

| Блок | Стан | Примітка |
|---|---|---|
| Блок 0: worktree, токенізатори, `ids/` | **виконано** | 8 токенізаторів + 4 контрольні перевірки; `lapa` скорочує UK-токени в 1.560× (6196 проти 9665 у `gemma3`) |
| Блок 1: попередня реєстрація (`PLAN.md`, `PLAN_E11.md`), інструментарій, тест `analyze_e11.py` | **виконано** | закомічено до будь-яких даних сітки; синтетичні тести E11 пройшли |
| Блок 2: TPU feasibility probe | **виконано** | звіт [TPU_FEASIBILITY.md](TPU_FEASIBILITY.md): зонд `catdlia/tenzo-survey-tpu-probe` (`TpuV5E8`) у черзі з `2026-12-18 20:20` (~14 год `QUEUED`), скасовано `2026-12-19 10:20:54` (0.00 / 1.00 TPU-год, квота 20.0 год/тиждень), висновок «не варто» |
| Блок 3: фаза (а), пріоритети 1–4 (`Qwen3-8B-Base`, `Llama-3.1-8B`, `Mistral-7B-v0.3`, `OLMo-2-1124-7B`) | **виконано** | `core1` (`qwen3`, `mistral`, `olmo2`) + `core1b` (`llama-3.1-8b` під A1 + `hf_v2_probe` на Qwen3); 64 рядки; виявлено артефакт BOS=`151643` на Qwen3 (див. поправку A2) |
| Блок 4: фаза (а), пріоритети 5–7 (`Gemma-3-12B-IT`, `MamayLM-Gemma-3-12B-IT-v1.0`, `Lapa v0.1.2`) | **виконано з заміною A3** | `core2` (1.795 GPU-год): `gemma-3-12b-it` і `mamaylm-gemma-3-12b-it-v1.0` пройшли V1+V2-lite на 1×T4; `lapa-v0.1.2-instruct` не пройшов V2-lite (`Q8_0` EN PPL `75.56`, UK `779.63`); зонд `hf_v2_probe` у `core3` довів, що висока PPL властива самому HF `bf16` чекпоінту на сирій прозі (EN `133.64`, UK `1752.30`), а не GGUF. Скори `lapa-v0.1.2-instruct` виключено назавжди; заміну `lapa-12b-pt` внесено поправкою A3 (`a270bf5`) та виконано у `ml2`/`edge2` |
| Блок 5: фаза (а), Spectra (`TriLM`/`FloatLM` 1.5B, 2.4B; CUDA + CPU `TQ2_0`) + `EuroLLM-9B-Instruct` + `Qwen3-nobos` | **виконано** (`core3` + `spectra-tq` + `spectra-tq2`) | `core3` (1.443 GPU-год): 6/6 CUDA PASS; CPU 1.5B (`TQ2_0`/`Q8_0`) і 2.4B `TriLM TQ2_0` у `spectra-tq` v3 + 2.4B (`FloatLM`/`TriLM Q8_0`) у `spectra-tq2` (0 GPU-год) — усі 6/6 пар P12f оцінено |
| Блок 6: фаза (в), багатомовний зріз `flores11` (6 мов, Q8_0) | **виконано** (`ml1` + `ml2`) | `ml1` (1.572 GPU-год, 9 моделей) + `ml2` (1.952 GPU-год, 3×12B включно з `lapa-12b-pt` для фаз (а)+(в)): усі 12/12 моделей × 6 мов пройшли V1 |
| Блок 7: фаза (б), краї ваг (`F16` `split_mode=layer` і `Q3_K_M`) | **виконано** (`edge1` + `edge2`) | `edge1` (1.300 GPU-год, 5×{7–9B}) + `edge2` (1.234 GPU-год, 3×12B включно з `F16` 2×T4 без OOM): усі 16/16 прогонів пройшли V1+V2-lite |
| Блок 8: попередній прогін E11 та фіналізація | **виконано** | попередній прогін E11 ([e11_preliminary.json](e11_preliminary.json), [e11_cells.csv](e11_cells.csv) — **неповні дані**), фінальні перевірки та звіт завершено |
| Блок 1 (A4, rot off): `norot1` + `norot2`, 12 валідних моделей | **виконано** | `catdlia/tenzo-survey-norot1` (9 моделей ≤9B, `0.8761` GPU-год) + `catdlia/tenzo-survey-norot2` (3×12B, `0.7750` GPU-год): усі 12/12 пройшли V1, V2-lite, перевірку rot-off (`n_rot_k = n_rot_v = 0`, `force disabled`), GGUF sha256 збігається; разом `12.7406 / 20.00` GPU-год |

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
  - `lapa-v0.1.2-instruct` (`lapa-llm/lapa-v0.1.2-instruct`): V1 `detok_raw=32/32` і `ids_eq=32/32` (`v1_passed=True`, при `llama_tokenize` EN `32/32`, UK `0/32`), але V2-lite **FAILED**: `Q8_0` EN PPL `75.56` (> 50), UK PPL `779.63` (> 500); `Q4_K_M` EN PPL `70.86`, UK PPL `936.24` (`CUDA0`, `splits=[2]`, `max_abs_dlp=0.0`).
  - **Діагностика `hf_v2_probe_lapa-v0.1.2-instruct.json` (виконано в `core3`, вікна 0–1):** нативний HF PyTorch `bfloat16` (`AutoModelForImageTextToText`, `hf_revision=10116908ee519a816cfcb4b4e90668ba8e0710a8`) на тих самих ids дає **EN PPL = `133.64`** (`nll=1590.93`, 325 ток), **UK PPL = `1752.30`** (`nll=2658.85`, 356 ток; win 0 `487.65`, win 1 `6120.24`), що майже тотожно з `llama.cpp` `bf16→Q8_0` CUDA (`130.78` / `1723.78`, `f16/f16`) та CPU (`132.84` / `1742.98`). Отже, аномальна перплексія властива самому SFT-чекпоінту на сирій не-чатній прозі, а не конвертації/рушію. Скори виключено назавжди.

### `catdlia/tenzo-survey-core3` (T4×2, 5193.8 с = 1.4427 GPU-сеансових год, коміт `fffdeb5`)

Усі 6 моделей пройшли V1 (`32/32`, `ids_file_equals_hf_encode=32/32`, `detok_raw_exact=32/32`, `tokenize_equal_windows=32/32`) та V2-lite (`CUDA0`, `splits=[2]`, `max_abs_dlp=0.0`):
- `qwen3-8b-base-nobos` (`Qwen/Qwen3-8B-Base`, `49e3418fbbbc`, `bos=-1`): V2-lite `Q8_0` EN PPL `15.71` (`nll=16310.8`, 5922 ток), UK PPL `4.45` (`nll=22473.3`, 15057 ток); `Q4_K_M` EN `16.23`, UK `4.54` (`fa=8`).
- `eurollm-9b-instruct` (`adamo1139/EuroLLM-9B-Instruct-ungated`, `0143ff1d1114`, дзеркало `utter-project/EuroLLM-9B-Instruct`, 4/4 LFS SHA-256 пройшли): V2-lite `Q8_0` EN PPL `14.16` (`nll=16718.5`, 6308 ток), UK PPL `8.86` (`nll=20318.6`, 9312 ток); `Q4_K_M` EN `14.69`, UK `9.13` (`fa=8`).
- `spectra-trilm-1.5b` (`SpectraSuite/TriLM_1.5B_Unpacked`, `444d5b303d78`, `bos=0`): `F16` EN `21.78` / UK `5.59` (`fa=4`), `Q8_0` EN `21.77` / UK `5.59` (`fa=8`), `Q4_K_M` EN `21.80` / UK `5.59` (`fa=8`), `Q3_K_M` EN `22.03` / UK `5.71` (`fa=4`).
- `spectra-floatlm-1.5b` (`SpectraSuite/FloatLM_1.5B`, `54b6956ab3c2`, `bos=0`): `F16` EN `19.53` / UK `4.89` (`fa=4`), `Q8_0` EN `19.53` / UK `4.89` (`fa=8`), `Q4_K_M` EN `19.84` / UK `5.07` (`fa=8`), `Q3_K_M` EN `20.82` / UK `5.50` (`fa=4`).
- `spectra-trilm-2.4b` (`SpectraSuite/TriLM_2.4B_Unpacked`, `f7f052385550`, `bos=0`): `F16` EN `20.00` / UK `4.91` (`fa=4`), `Q8_0` EN `20.00` / UK `4.91` (`fa=8`), `Q4_K_M` EN `20.02` / UK `4.92` (`fa=8`), `Q3_K_M` EN `20.21` / UK `4.99` (`fa=4`).
- `spectra-floatlm-2.4b` (`SpectraSuite/FloatLM_2.4B`, `6107a85d9bc1`, `bos=0`): `F16` EN `17.91` / UK `4.54` (`fa=4`), `Q8_0` EN `17.90` / UK `4.54` (`fa=8`), `Q4_K_M` EN `18.18` / UK `4.66` (`fa=8`), `Q3_K_M` EN `18.81` / UK `4.94` (`fa=4`).

### `catdlia/tenzo-survey-spectra-tq` v3 (CPU, 0 GPU-год, коміт `4fd37ba`, таймаут 8 год після 4/6 прогонів)

- **Прийнято (V1 `32/32` `detok_raw` та V2-lite `passed=True`, `byte_identical={'en': True, 'uk': True}`, `kv=['CPU']`, `splits=[1]`, `fa=7`):**
  - `spectra-trilm-1.5b` (`TQ2_0`, 168 `TQ2_0` тензорів із 219, `482 MB`, sha `7a9b71d195a7`): EN PPL `21.88`, UK PPL `5.60` (`max_abs_dlp=0.0`); `Q8_0` (`1bbf2f1ec234`): EN PPL `21.77`, UK PPL `5.59`.
  - `spectra-floatlm-1.5b` (`Q8_0`, sha `803edec23f0d`): EN PPL `19.54`, UK PPL `4.89` (`max_abs_dlp=0.0`).
  - `spectra-trilm-2.4b` (`TQ2_0`, 210 `TQ2_0` тензорів із 273, `737 MB`, sha `fa3473b17f2e`): EN PPL `20.07`, UK PPL `4.92` (`max_abs_dlp=0.0`).
- **Виключено як неповний (сесія перервалась на 8-год таймауті CPU `CANCEL_ACKNOWLEDGED`):** `spectra-trilm-2.4b.cpu-avx2-kaggle.q8_0` (7/14 файлів, без `v2lite`); для завершення CPU-порівняння 2.4B створено окреме CPU-ядро `catdlia/tenzo-survey-spectra-tq2` (`spectra-floatlm-2.4b Q8_0` + `spectra-trilm-2.4b Q8_0`, 0 GPU-год).

### `catdlia/tenzo-survey-spectra-tq2` (CPU, 17754.4 с = 4.93 CPU-год, 0 GPU-год, коміт `8a9c1c3`)

- `spectra-floatlm-2.4b` (`Q8_0`, sha `44f16474e902`, побітово тотожний `core3`) та `spectra-trilm-2.4b` (`Q8_0`, sha `80730dbc3aa9`, тотожний `core3`) пройшли V1 (`32/32` `detok_raw`) та V2-lite (`passed=True`, `cpu_byte_identical_0_1={'en': True, 'uk': True}`, `kv=['CPU']`, `fa=7`, EN PPL `17.91` / UK `4.54` і `20.00` / `4.91`).

### `catdlia/tenzo-survey-norot1` (T4×2, 3154.1 с = 0.8761 GPU-сеансових год, коміт `4eefb0c`, `LLAMA_ATTN_ROT_DISABLE=1`)

- **9/9 моделей ≤9B** (`qwen3-8b-base-nobos`, `olmo-2-1124-7b`, `eurollm-9b-instruct`, `llama-3.1-8b`, `mistral-7b-v0.3`, `spectra-trilm-1.5b`, `spectra-floatlm-1.5b`, `spectra-trilm-2.4b`, `spectra-floatlm-2.4b`) пройшли V1 (`kernel_meta_norot1.json`: `v1.flores32 rc=0`, `vocab_ok=true`, `v1_ok=true`; ids ті самі, що в rot on) та V2-lite (`passed=True`, EN/UK PPL у межах, детермінізм `max_abs_window_dNLL=0.0`, `kv=['CUDA0']`, `splits=[2]`, `fa=5`).
- **rot-off гейт:** `rot_disable=true`, `rot_ok=true`, `rot_disabled_count=5`, `n_rot_k_vals=[0,0,0,0,0]`, `n_rot_v_vals=[0,0,0,0,0]`; у `run.log` кожної моделі 5× `attention rotation force disabled (LLAMA_ATTN_ROT_DISABLE)`, `n_rot_k = 0`, `n_rot_v = 0`, `flash_attn = enabled`; усі 10 score-файлів на модель мають header `backend=cuda-norot`, `rot=na|off`, `n_rot_k=0`, `n_rot_v=0`, `rot_disabled=1`, `fa=1`.
- **GGUF sha256:** `Q8_0` хеші побітово збігаються з `meta.json` для всіх 9 моделей; `f16/f16` PPL EN/UK тотожні rot on (Δ = 0.0).

### `catdlia/tenzo-survey-norot2` (T4×2, 2790.0 с = 0.7750 GPU-сеансових год, коміт `5af5bd8`, `LLAMA_ATTN_ROT_DISABLE=1`)

- **3/3 моделі 12B** (`gemma-3-12b-it`, `mamaylm-gemma-3-12b-it-v1.0`, `lapa-12b-pt`) пройшли V1 (`v1_ok=True`; output `v1_<model>_flores32.json` побітово збігається з уже закоміченими файлами) і V2-lite (`passed=True`, `max_abs_window_dNLL=0.0`):
  - `gemma-3-12b-it`: EN/UK PPL `21.92 / 10.98`; `gguf_sha256 Q8_0 = 889d41ace887…` (збігається з `meta.json`).
  - `mamaylm-gemma-3-12b-it-v1.0`: EN/UK PPL `14.63 / 7.15`; `gguf_sha256 = ddc38ae9fed6…` (збігається).
  - `lapa-12b-pt`: EN/UK PPL `15.44 / 20.27`; `gguf_sha256 = 54e095d3758b…` (збігається).
- **rot-off гейт:** `rot_disable=true`, `rot_ok=true`, `rot_disabled_count=10`, `n_rot_k_vals=[0]×10`, `n_rot_v_vals=[0]×10`, `fa_enabled_count=5`, `splits=[2]`, `kv_buffers=['CUDA0']`; у кожному `run.log` 10× `attention rotation force disabled`, 5× `flash_attn = enabled`, `n_rot_k = 0`, `n_rot_v = 0`; усі 30 score-файлів мають header `backend=cuda-norot`, `rot=na|off`, `n_rot_k=0`, `n_rot_v=0`, `rot_disabled=1`, `fa=1`. `f16/f16` PPL EN/UK тотожні rot on для всіх трьох моделей (Δ = 0.0).

## 2b. Аудит провалу V2-lite на `lapa-v0.1.2-instruct` (модель vs конвертація токенізатора vs наш скорер)

У `core2` модель `lapa-llm/lapa-v0.1.2-instruct` (SFT-чекпоінт, `hf_revision=10116908ee519a816cfcb4b4e90668ba8e0710a8`) провалила гейт V2-lite (задані межі `[2.0, 50.0]` для EN та `[2.0, 500.0]` для UK, 32 вікна FLORES-32, `CUDA0`, `splits=[2]`):
- **`Q8_0` (`v2lite_lapa-v0.1.2-instruct_cuda_q8_0.json`):** EN `scored_tokens=5891`, `nll_sum=25477.92`, **PPL = `75.56`** (> 50); UK `scored_tokens=6196`, `nll_sum=41258.00`, **PPL = `779.62`** (> 500); `all_finite=True`, детермінізм вікон 0–1: `max_abs_dlp=0.0`, `max_abs_window_dNLL=0.0`, `cpu_byte_identical_0_1={'en': True, 'uk': True}`.
- **`Q4_K_M` (`v2lite_lapa-v0.1.2-instruct_cuda_q4_k_m.json`):** EN `nll_sum=25099.63`, **PPL = `70.86`**; UK `nll_sum=42392.25`, **PPL = `936.24`**; `all_finite=True`, `max_abs_dlp=0.0`, `cpu_byte_identical_0_1={'en': True, 'uk': True}`.

Нижче розібрано три можливі джерела помилки за даними [v1_lapa-v0.1.2-instruct_flores32.json](validation/v1_lapa-v0.1.2-instruct_flores32.json), [hf_v2_probe_lapa-v0.1.2-instruct.json](validation/hf_v2_probe_lapa-v0.1.2-instruct.json) і контролю `lapa-12b-pt`:

1. **Чи винна конвертація токенізатора (GGUF `vocab` проти HF)? Ні.**
   - V1 (`v1_passed=True`): у GGUF перенесено всі `n_vocab=262208` токенів (`vocab_type=1`, `bos=2`, `eos=1`, `add_bos=1`, `add_eos=0`, `n_vocab_equals_hf_rows=True`), SHA-256 `tokenizer.json` = `8332e5faa6f7b459e807033e1be87ec09697b04524bc01f5961a98ce8224d5d1`.
   - На всіх 32/32 вікнах EN і UK `ids_file_equals_hf_encode=32/32`, `detok_exact=32/32`, `detok_equals_source_text=32/32`, `detok_raw_exact=32/32`.
   - На UK `llama_tokenize()` розходиться з HF (`tokenize_equal_windows=0/32`, `5513` відмінних позицій проти `32/32` на EN), проте наш скорер `llamacpp_score_survey` **не викликає `llama_tokenize()`**, а напряму подає перевірені HF `ids` (бієкція `id → piece` ідентична на 100%).
   - **Контрольний доказ (`lapa-12b-pt`):** базова модель [v1_lapa-12b-pt_flores32.json](validation/v1_lapa-12b-pt_flores32.json) має **той самий** `hf_tokenizer_sha256` (`8332e5faa6...`), ту саму розбіжність `llama_tokenize()` UK `0/32` (`5513` позицій), той самий `convert_hf_to_gguf.py` (з `tokenizer.model` від `lapa-v0.1.2-instruct`) і ті самі `ids/`, але дає здорову перплексію **EN PPL = `15.44`, UK PPL = `20.27`** (`Q8_0`, V2-lite PASS).
2. **Чи винен наш скорер (`llamacpp_score_survey`) або конвертація ваг GGUF? Ні.**
   - Пряма звірка вікон 0–1 (ті самі `ids` із `bos=2`, `EN 325` ток, `UK 356` ток) у [hf_v2_probe_lapa-v0.1.2-instruct.json](validation/hf_v2_probe_lapa-v0.1.2-instruct.json) (`core3`):
     - **Нативний HF PyTorch `bfloat16`** (`AutoModelForImageTextToText`, повністю без `llama.cpp` і нашого скорера): EN `nll_sum=1590.93`, **PPL = `133.64`** (win 0 `90.84`, win 1 `197.08`); UK `nll_sum=2658.85`, **PPL = `1752.30`** (win 0 `487.65`, win 1 `6120.24`).
     - **`llama.cpp` CUDA (`bf16 → Q8_0`, `f16/f16`):** EN `nll_sum=1583.90`, **PPL = `130.78`** (`ratio=0.99558` vs HF); UK `nll_sum=2653.01`, **PPL = `1723.78`** (`ratio=0.99780` vs HF).
     - **`llama.cpp` CPU (`bf16 → Q8_0`, `f16/f16`):** EN `nll_sum=1588.98`, **PPL = `132.84`** (`ratio=0.99878` vs HF); UK `nll_sum=2656.95`, **PPL = `1742.98`** (`ratio=0.99929` vs HF).
     - Перші по-токенні значення NLL збігаються до ~0.01–0.06 (напр., EN win 0: HF `[5.19, 10.81, 8.21, 0.34, ...]` vs `llama.cpp` CUDA `[5.21, 10.76, 8.26, 0.33, ...]`; EN win 1: `15.89` vs `15.83`).
3. **Висновок — причина у самій моделі та політика виключення:**
   - Аномально висока перплексія (`EN 75.56 / UK 779.62` на 32 вікнах, `EN 133.64 / UK 1752.30` на вікнах 0–1) відтворюється безпосередньо в нативному HF `bf16` і спричинена самою SFT-моделлю **`lapa-v0.1.2-instruct`** на сирій не-чатній прозі FLORES.
   - У `scores/` та [table_survey.csv](table_survey.csv) міститься **0 рядків** `lapa-v0.1.2-instruct` — її результати лишаються виключеними назавжди; нові скори не додавались, а заміну на базову модель `lapa-12b-pt` проведено виключно після пререєстрованої поправки A3 (`a270bf5`).

## 3. Таблиця та вердикти P12a–P12f

Повна таблиця (646 рядків, 128 прогонів — E12 + A4 rot off для 12/12 валідних моделей завершено): [table_survey.md](table_survey.md) · CSV: [table_survey.csv](table_survey.csv) · Рисунок: [fig_survey_R_vs_rel_en.png](fig_survey_R_vs_rel_en.png) ([PDF](fig_survey_R_vs_rel_en.pdf), дані [CSV](fig_survey_R_vs_rel_en.csv)).

Повні вердикти E12 за попередньо зареєстрованими правилами (`PLAN.md` + A1–A3) для **rot on**:
- **P12a (QK-norm, `Q8_0`, FLORES-32, K=`q4_0`):** усі 5 QK-norm моделей (`+` контроль `qwen3-8b-base`) мають вердикт **`confirmed`** (`rel_EN < 5%`):
  - `gemma-3-12b-it`: `q4_0/f16` `rel_EN = -0.38% [-0.60, -0.16]`, `q4_0/q4_0` `-0.27% [-0.52, -0.01]` → `confirmed`.
  - `mamaylm-gemma-3-12b-it-v1.0`: `q4_0/f16` `rel_EN = -0.08% [-0.30, +0.14]`, `q4_0/q4_0` `+0.06% [-0.14, +0.26]` → `confirmed`.
  - `lapa-12b-pt`: `q4_0/f16` `rel_EN = +0.15% [-0.01, +0.29]`, `q4_0/q4_0` `+0.23% [+0.11, +0.37]` → `confirmed`.
  - `olmo-2-1124-7b`: `q4_0/f16` `rel_EN = +0.07% [-0.08, +0.22]`, `q4_0/q4_0` `+0.24% [+0.05, +0.44]` → `confirmed`.
  - `qwen3-8b-base-nobos` (`bos=-1`, чистий прогін): `q4_0/f16` `rel_EN = +0.56% [-0.03, +1.21]`, `q4_0/q4_0` `+0.55% [+0.04, +1.09]` → `confirmed` (`R(q4_0/q4_0) = +1.17 [+0.46, +1.92]` pp, `f16/q4_0` EN `+0.11%` / UK `+0.15%`, `R = +0.04` pp — артефакт `-0.52%` повністю зник).
  - `qwen3-8b-base` (`bos=151643`): `q4_0/f16` `rel_EN = +0.67% [-0.31, +1.67]`, `q4_0/q4_0` `+0.05% [-0.66, +0.73]` → `confirmed`.
- **P12b (без bias, без QK-norm, `Q8_0`, FLORES-32, K=`q4_0`):** усі 3 моделі **`confirmed`**:
  - `llama-3.1-8b`: `q4_0/f16` `rel_EN = +0.19% [-0.01, +0.39]`, `q4_0/q4_0` `+0.26% [+0.04, +0.48]` → `confirmed`.
  - `mistral-7b-v0.3`: `q4_0/f16` `rel_EN = +0.09% [-0.03, +0.22]`, `q4_0/q4_0` `+0.20% [+0.03, +0.37]` → `confirmed`.
  - `eurollm-9b-instruct`: `q4_0/f16` `rel_EN = +0.12% [-0.01, +0.27]`, `q4_0/q4_0` `+0.17% [+0.03, +0.31]` → `confirmed`.
- **P12c (`q8_0/q8_0`):** 16/17 прогонів **`confirmed`** (усі в межах `[-0.2, +0.2]` pp: 8 валідних CUDA-моделей, `lapa-12b-pt` `+0.01 [-0.02, +0.05]` pp, 4 Spectra CUDA і 4 Spectra CPU у `Q8_0`); лише артефактний `qwen3-8b-base` (`bos=151643`) `inconclusive` (`-0.17 [-0.48, +0.08]`).
- **P12d (`rel_EN >= 1%`):** 6 клітинок (лише `Qwen3` у `Q4_K_M` та `Q3_K_M`, усі інші моделі мають `rel_EN < 1%`): додано `qwen3-8b-base-nobos.cuda.q3_k_m` `q4_0/q4_0` (`rel_EN=+2.09%`, `R=+0.40 [-0.94, +1.71]` pp — `inconclusive`), усі 6 `inconclusive`.
- **P12e (ваги × кеш, `q4_0/q4_0`):** 12/13 прогонів (`11/12` валідних без `qwen3-8b-base`) `inconclusive` (включно з `lapa-12b-pt` `R(Q8_0)=+0.07`, `R(Q4_K_M)=-0.08`, `ΔR=-0.15 [-0.48, +0.19]` pp), `qwen3-8b-base-nobos` **`refuted`** (`R(Q8_0)=+1.17` pp, `R(Q4_K_M)=+0.03` pp, `ΔR = -1.14 [-2.03, -0.33]` pp). На Spectra `Q3_K_M` проти `Q8_0`: `FloatLM` дає більший розрив (`1.5B` `R=+0.73` pp vs `+0.50`, `2.4B` `+0.48` vs `+0.39`), тоді як `TriLM` залишається близько нуля (`1.5B` `+0.02`, `2.4B` `+0.08`).
- **Взаємодія ваг × кешу (спільна база `(Q8_0, f16/f16)` по всіх CUDA-прогонах):**
  - Під `Q4_K_M`: ефекти ваг і KV `q4_0/q4_0` майже адитивні (`|I| <= 0.43` pp, CI перетинає 0 у 12/13 прогонів включно з `qwen3-8b-base`), крім субадитивного `qwen3-8b-base-nobos` (`I = -1.14 [-2.03, -0.32]` pp, `R_w_only = +0.24` pp).
  - Під `Q3_K_M`: агресивна квантизація ваг сама по собі створює мовний розрив `R_w_only_vs_q8 = +0.47..+5.24` pp по всіх 12 моделях (`+0.47` у `gemma-3-12b-it`, `+1.33..+3.90` у 5 моделей `7B–9B`, `+5.24` у `spectra-floatlm-1.5b`); у парі з `q4_0/q4_0` (`R_both = +0.60..+6.06` pp) для `gemma-3-12b-it` (`I = +0.74 [+0.18, +1.27]` pp) і `llama-3.1-8b` (`I = +0.42 [+0.02, +0.80]` pp) фіксується суперадитивне підсилення (`I > 0`), тоді як у решти 10 моделей CI охоплює 0.
- **P12f (Spectra `TriLM` vs `FloatLM` під `q4_0/q4_0`):** CUDA-пари (обидві у `Q8_0`, обидві визначені, `rel_EN < 0.3%` — малий знаменник) **`inconclusive`**:
  - `spectra_1.5b_cuda_q8`: `ratio_lt4(TriLM) = 1.99 [1.00, 6.16]`, `FloatLM = 1.42 [1.09, 1.94]`, `Δ = +0.57 [-0.49, +4.64]` (`inconclusive`).
  - `spectra_2.4b_cuda_q8`: `ratio_lt4(TriLM) = 1.11 [0.56, 2.45]`, `FloatLM = 1.61 [1.14, 2.58]`, `Δ = -0.50 [-1.61, +0.82]` (`inconclusive`).
  - `spectra_1.5b_cpu_tq2` (`TriLM TQ2_0` vs `FloatLM Q8_0`, CPU): `ratio_lt4(TriLM) = 1.21 [0.60, 2.95]`, `FloatLM = 1.54 [1.19, 2.10]`, `Δ = -0.33 [-1.20, +1.50]` (`inconclusive`; `TriLM` `rel_EN=+0.14%`, `R=+0.07` pp проти `FloatLM` `rel_EN=+0.26%`, `R=+0.57` pp).
  - `spectra_1.5b_cpu_q8` (`TriLM Q8_0` vs `FloatLM Q8_0`, CPU): `ratio_lt4(TriLM) = 1.05 [0.39, 2.82]`, `FloatLM = 1.54 [1.19, 2.10]`, `Δ = -0.49 [-1.43, +1.38]` (`inconclusive`; `TriLM` `R=-0.00` pp).
  - `spectra_2.4b_cpu_tq2` (`TriLM TQ2_0` vs `FloatLM Q8_0`, CPU): `ratio_lt4(TriLM) = 1.34 [0.68, 3.18]`, `FloatLM = 1.30 [0.93, 1.87]`, `Δ = +0.04 [-0.81, +1.84]` (`inconclusive`; `TriLM` `rel_EN=+0.04%`, `R=+0.08` pp проти `FloatLM` `rel_EN=+0.24%`, `R=+0.43` pp).
  - `spectra_2.4b_cpu_q8` (`TriLM Q8_0` vs `FloatLM Q8_0`, CPU): `ratio_lt4(TriLM) = 0.95 [0.48, 2.02]`, `FloatLM = 1.30 [0.93, 1.87]`, `Δ = -0.35 [-1.14, +0.77]` (`inconclusive`; `TriLM` `rel_EN=+0.11%`, `R=+0.01` pp).
  - Підсумок P12f (6/6 пар оцінено, обидві визначені всюди): усі 6 вердиктів **`inconclusive`** через дуже малу шкоду реального KV `q4_0/q4_0` у `llama.cpp` (`rel_EN = 0.04–0.29%` → широкий знаменник `ratio_lt4`); при цьому абсолютно `FloatLM` стабільно зазнає більшого розриву (`R = +0.39..+0.57` pp), ніж `TriLM` (`R = -0.00..+0.09` pp).
- **Трійка Gemma-3-12B (описово, `q4_0/q4_0`, шкода ≈ 0; `lapa-v0.1.2-instruct` виключено, заміна `lapa-12b-pt` пройшла валідацію):**
  - `gemma-3-12b-it` (`Q8_0`): `φ_UK=1.641`, `κ_UK=1.273`, `rel_EN=-0.27%`, `rel_UK=-0.51%`, `R=-0.24 [-0.67, +0.23]` pp; (`Q4_K_M`: `R=+0.19 [-0.16, +0.55]` pp; `Q3_K_M`: `R=+0.49 [+0.17, +0.80]` pp).
  - `mamaylm-gemma-3-12b-it-v1.0` (`Q8_0`): `φ_UK=1.641`, `κ_UK=1.203`, `rel_EN=+0.06%`, `rel_UK=+0.45%`, `R=+0.39 [+0.14, +0.66]` pp; (`Q4_K_M`: `R=+0.22 [-0.04, +0.48]` pp; `Q3_K_M`: `R=+0.05 [-0.26, +0.34]` pp).
  - `lapa-12b-pt` (`Q8_0`): `φ_UK=1.052`, `κ_UK=1.156`, `rel_EN=+0.23%`, `rel_UK=+0.30%`, `R=+0.07 [-0.10, +0.23]` pp; (`Q4_K_M`: `R=-0.08 [-0.35, +0.20]` pp; `Q3_K_M`: `R=+0.01 [-0.17, +0.20]` pp).
- **Описово: `R` проти `rel_EN`, `q5_1/q5_1` та `flores11` ([fig_survey_R_vs_rel_en.png](fig_survey_R_vs_rel_en.png) / [csv](fig_survey_R_vs_rel_en.csv)):**
  - `q5_1/q5_1` (`Q8_0`, 12 валідних моделей `FLORES-32`): практично безвтратний (`rel_EN` у `[-0.141%, +0.089%]`, `R` у `[-0.01, +0.30]` pp).
  - По всій валідній сітці E12 (без артефактного `qwen3-8b-base`) максимальне `rel_EN` не перевищує `+2.09%` (`qwen3-8b-base-nobos` `Q3_K_M`, `q4_0/q4_0`); у `flores11` (`60` не-EN клітинок під `Q8_0`, `q4_0/q4_0`) лише `qwen3-8b-base-nobos` має `rel_EN >= 1%` (`+1.94%`), а розрив `R` по всіх 12 моделях і 5 мовах тримається в `[-0.43, +0.47]` pp.
- **Стійкість (stability_checks, rot on):** 8/11 клітинок з `rel_EN >= 1%` мають `R > 0` (`n_R_ci_gt_0 = 0`, `n_R_ci_lt_0 = 0`).

### A4 rot off: вердикти P12a–P12c окремо для rot off та парне порівняння rot on vs rot off

Обсяг A4: 12 валідних моделей survey (усі, крім виключеного назавжди `lapa-v0.1.2-instruct` і артефактного `qwen3-8b-base` з BOS=`151643`, для якого rot-off прогону немає): `Q8_0`, FLORES-32 EN/UK, 5 KV-конфігів (`f16/f16`, `q8_0/q8_0`, `q4_0/f16`, `f16/q4_0`, `q4_0/q4_0`), 32 вікна, T4, llama.cpp v1.2.0 (`7b923e6`). Усі 12/12 пройшли V1, V2-lite і жорсткий rot-off гейт; `f16/f16` PPL EN/UK тотожні rot on і rot off у всіх 12 моделей (Δ=0.0).

- **P12a (rot off, QK-norm, `Q8_0`, FLORES-32, K=`q4_0`):** усі 5 QK-norm моделей **`confirmed`** (обидві конфігурації `q4_0/f16`, `q4_0/q4_0`, `rel_EN < 5%`):
  - `gemma-3-12b-it`: `q4_0/f16` `rel_EN = -0.54% [-0.83, -0.24]`, `q4_0/q4_0` `-0.58% [-0.94, -0.20]` → `confirmed`.
  - `mamaylm-gemma-3-12b-it-v1.0`: `q4_0/f16` `+0.33% [+0.07, +0.57]`, `q4_0/q4_0` `+0.42% [+0.18, +0.67]` → `confirmed`.
  - `lapa-12b-pt`: `q4_0/f16` `+0.29% [+0.09, +0.49]`, `q4_0/q4_0` `+0.38% [+0.17, +0.60]` → `confirmed`.
  - `olmo-2-1124-7b`: `q4_0/f16` `+0.09% [-0.11, +0.25]`, `q4_0/q4_0` `+0.46% [+0.26, +0.68]` → `confirmed`.
  - `qwen3-8b-base-nobos` (`bos=-1`): `q4_0/f16` `+1.11% [+0.57, +1.67]`, `q4_0/q4_0` `+1.28% [+0.65, +1.92]` → `confirmed`. (`qwen3-8b-base` з BOS=`151643` у rot off не запускався — відомий артефакт A2.)
- **P12b (rot off, без bias, без QK-norm, `Q8_0`, FLORES-32, K=`q4_0`):** усі 3 моделі **`confirmed`**:
  - `eurollm-9b-instruct`: `q4_0/f16` `+0.55% [+0.33, +0.77]`, `q4_0/q4_0` `+0.55% [+0.28, +0.82]` → `confirmed`.
  - `llama-3.1-8b`: `q4_0/f16` `+0.21% [-0.15, +0.53]`, `q4_0/q4_0` `+0.23% [-0.11, +0.54]` → `confirmed`.
  - `mistral-7b-v0.3`: `q4_0/f16` `+0.18% [+0.03, +0.32]`, `q4_0/q4_0` `+0.27% [+0.10, +0.44]` → `confirmed`.
- **P12c (rot off, `q8_0/q8_0`):** **11/12 `confirmed`** (усі в межах `[-0.2, +0.2]` pp: 8 CUDA-моделей, крім `qwen3-8b-base-nobos`, і 4 Spectra); `qwen3-8b-base-nobos` **`inconclusive`** (`R = +0.14 [-0.00, +0.29]` pp; верхня межа 0.285 > 0.2). Усі інші 11 мають `|R| <= 0.10` pp.
- **P12d (rot off, `rel_EN >= 1%`):** 3 клітинки, усі **`confirmed`**:
  - `qwen3-8b-base-nobos` `q4_0/q4_0`: `rel_EN = +1.28%`, `R = +0.98 [+0.19, +1.76]` pp.
  - `qwen3-8b-base-nobos` `q4_0/f16`: `rel_EN = +1.11%`, `R = +0.85 [+0.06, +1.63]` pp.
  - `spectra-floatlm-1.5b` `q4_0/q4_0`: `rel_EN = +1.06%`, `R = +0.73 [+0.42, +1.03]` pp.
- **Стійкість (stability_checks):** rot on — 11 клітинок з `rel_EN >= 1%`, 8/11 `R > 0`, `n_R_ci_gt_0 = 0`, `n_R_ci_lt_0 = 0`; rot off — 3 клітинки, 3/3 `R > 0`, `n_R_ci_gt_0 = 3`, `n_R_ci_lt_0 = 0`; разом — 14 клітинок, 11/14 `R > 0`, `n_R_ci_gt_0 = 3`, `n_R_ci_lt_0 = 0` (описово, без заяв про множинні порівняння).
- **Парне порівняння rot on vs rot off (описово; A4 не реєструє формального вердикту для цього порівняння):** нижче всі 12 моделей × 4 квантовані конфігурації (`Q8_0`, FLORES-32 EN/UK, 32 вікна, T4; значення `rel_EN` у %, `R` у п.п., Δ = off − on; 95% CI парного бутстрепу). CI `Δrel_EN` не перетинає 0 у 9 клітинках: `eurollm-9b-instruct` `q4_0/f16` `+0.42 [+0.16, +0.69]`, `q4_0/q4_0` `+0.38 [+0.07, +0.70]`; `mamaylm-gemma-3-12b-it-v1.0` `q4_0/f16` `+0.41 [+0.13, +0.69]`, `q4_0/q4_0` `+0.36 [+0.05, +0.65]`; `qwen3-8b-base-nobos` `q8_0/q8_0` `-0.17 [-0.34, -0.01]`; `spectra-floatlm-1.5b` `q4_0/f16` `+0.77 [+0.45, +1.08]`, `q4_0/q4_0` `+0.77 [+0.50, +1.04]`; `spectra-floatlm-2.4b` `q4_0/f16` `+0.59 [+0.28, +0.92]`, `q4_0/q4_0` `+0.51 [+0.28, +0.75]`. CI `ΔR` не перетинає 0 лише у 3 клітинках: `gemma-3-12b-it` `f16/q4_0` `+0.22 [+0.02, +0.42]` pp, `llama-3.1-8b` `q4_0/q4_0` `+0.47 [+0.06, +0.88]` pp, `qwen3-8b-base-nobos` `q8_0/q8_0` `+0.19 [+0.02, +0.36]` pp; у решті 45 CI охоплює 0. Це лише опис виміряних змін, без механістичних і причинних тверджень; поза обсягом A4 (інші ваги/мови/пристрої) нічого не екстраполюється.

| model | K/V | rel_EN on | rel_EN off | Δrel_EN [95% CI] | R on | R off | ΔR [95% CI] |
|---|---|---:|---:|---|---:|---:|---|
| eurollm-9b-instruct | q8_0/q8_0 | +0.02 | +0.01 | -0.01 [-0.05, +0.02] | -0.04 | +0.00 | +0.04 [-0.00, +0.10] |
| eurollm-9b-instruct | q4_0/f16 | +0.12 | +0.55 | +0.42 [+0.16, +0.69] | +0.08 | -0.14 | -0.22 [-0.55, +0.13] |
| eurollm-9b-instruct | f16/q4_0 | +0.03 | +0.06 | +0.04 [-0.08, +0.16] | -0.07 | -0.01 | +0.06 [-0.10, +0.23] |
| eurollm-9b-instruct | q4_0/q4_0 | +0.17 | +0.55 | +0.38 [+0.07, +0.70] | +0.05 | -0.15 | -0.20 [-0.53, +0.10] |
| gemma-3-12b-it | q8_0/q8_0 | -0.02 | +0.01 | +0.02 [-0.03, +0.08] | +0.03 | +0.06 | +0.02 [-0.07, +0.12] |
| gemma-3-12b-it | q4_0/f16 | -0.38 | -0.54 | -0.16 [-0.52, +0.22] | -0.05 | +0.14 | +0.20 [-0.40, +0.79] |
| gemma-3-12b-it | f16/q4_0 | +0.03 | -0.09 | -0.12 [-0.26, +0.01] | -0.06 | +0.16 | +0.22 [+0.02, +0.42] |
| gemma-3-12b-it | q4_0/q4_0 | -0.27 | -0.58 | -0.31 [-0.75, +0.13] | -0.24 | +0.22 | +0.46 [-0.20, +1.09] |
| lapa-12b-pt | q8_0/q8_0 | +0.00 | -0.01 | -0.01 [-0.03, +0.02] | +0.01 | +0.01 | -0.00 [-0.05, +0.04] |
| lapa-12b-pt | q4_0/f16 | +0.15 | +0.29 | +0.14 [-0.11, +0.41] | +0.11 | +0.21 | +0.10 [-0.25, +0.39] |
| lapa-12b-pt | f16/q4_0 | +0.06 | -0.00 | -0.06 [-0.16, +0.03] | -0.05 | -0.02 | +0.03 [-0.10, +0.16] |
| lapa-12b-pt | q4_0/q4_0 | +0.23 | +0.38 | +0.15 [-0.08, +0.36] | +0.07 | +0.16 | +0.09 [-0.17, +0.35] |
| llama-3.1-8b | q8_0/q8_0 | +0.04 | +0.06 | +0.02 [-0.02, +0.06] | -0.07 | -0.10 | -0.03 [-0.08, +0.02] |
| llama-3.1-8b | q4_0/f16 | +0.19 | +0.21 | +0.02 [-0.42, +0.39] | +0.31 | +0.74 | +0.42 [-0.02, +0.88] |
| llama-3.1-8b | f16/q4_0 | +0.15 | +0.09 | -0.06 [-0.24, +0.10] | -0.11 | -0.02 | +0.08 [-0.14, +0.32] |
| llama-3.1-8b | q4_0/q4_0 | +0.26 | +0.23 | -0.04 [-0.39, +0.28] | +0.20 | +0.67 | +0.47 [+0.06, +0.88] |
| mamaylm-gemma-3-12b-it-v1.0 | q8_0/q8_0 | +0.03 | +0.01 | -0.02 [-0.07, +0.03] | -0.03 | -0.01 | +0.02 [-0.05, +0.09] |
| mamaylm-gemma-3-12b-it-v1.0 | q4_0/f16 | -0.08 | +0.33 | +0.41 [+0.13, +0.69] | +0.37 | +0.02 | -0.35 [-0.80, +0.08] |
| mamaylm-gemma-3-12b-it-v1.0 | f16/q4_0 | +0.04 | -0.05 | -0.09 [-0.22, +0.04] | -0.04 | +0.08 | +0.12 [-0.08, +0.31] |
| mamaylm-gemma-3-12b-it-v1.0 | q4_0/q4_0 | +0.06 | +0.42 | +0.36 [+0.05, +0.65] | +0.39 | +0.09 | -0.30 [-0.74, +0.13] |
| mistral-7b-v0.3 | q8_0/q8_0 | -0.01 | +0.02 | +0.02 [-0.01, +0.05] | +0.04 | +0.05 | +0.01 [-0.03, +0.04] |
| mistral-7b-v0.3 | q4_0/f16 | +0.09 | +0.18 | +0.08 [-0.11, +0.29] | +0.26 | +0.29 | +0.03 [-0.32, +0.37] |
| mistral-7b-v0.3 | f16/q4_0 | +0.03 | +0.06 | +0.03 [-0.07, +0.13] | -0.02 | -0.01 | +0.01 [-0.14, +0.16] |
| mistral-7b-v0.3 | q4_0/q4_0 | +0.20 | +0.27 | +0.07 [-0.11, +0.26] | +0.05 | +0.22 | +0.17 [-0.11, +0.45] |
| olmo-2-1124-7b | q8_0/q8_0 | -0.01 | -0.03 | -0.02 [-0.06, +0.02] | +0.00 | +0.01 | +0.01 [-0.04, +0.06] |
| olmo-2-1124-7b | q4_0/f16 | +0.07 | +0.09 | +0.02 [-0.26, +0.26] | +0.06 | +0.24 | +0.18 [-0.09, +0.49] |
| olmo-2-1124-7b | f16/q4_0 | +0.11 | +0.20 | +0.09 [-0.05, +0.25] | +0.00 | +0.09 | +0.09 [-0.12, +0.27] |
| olmo-2-1124-7b | q4_0/q4_0 | +0.24 | +0.46 | +0.22 [-0.03, +0.48] | +0.10 | +0.11 | +0.01 [-0.35, +0.35] |
| qwen3-8b-base-nobos | q8_0/q8_0 | +0.03 | -0.14 | -0.17 [-0.34, -0.01] | -0.05 | +0.14 | +0.19 [+0.02, +0.36] |
| qwen3-8b-base-nobos | q4_0/f16 | +0.56 | +1.11 | +0.55 [-0.28, +1.29] | +1.00 | +0.85 | -0.15 [-1.14, +0.89] |
| qwen3-8b-base-nobos | f16/q4_0 | +0.11 | +0.09 | -0.03 [-0.23, +0.17] | +0.04 | +0.11 | +0.08 [-0.15, +0.30] |
| qwen3-8b-base-nobos | q4_0/q4_0 | +0.55 | +1.28 | +0.73 [-0.04, +1.47] | +1.17 | +0.98 | -0.19 [-1.22, +0.86] |
| spectra-floatlm-1.5b | q8_0/q8_0 | +0.01 | +0.02 | +0.01 [-0.03, +0.05] | -0.01 | -0.03 | -0.02 [-0.07, +0.04] |
| spectra-floatlm-1.5b | q4_0/f16 | +0.19 | +0.96 | +0.77 [+0.45, +1.08] | +0.48 | +0.61 | +0.13 [-0.28, +0.54] |
| spectra-floatlm-1.5b | f16/q4_0 | +0.11 | +0.09 | -0.02 [-0.10, +0.06] | +0.01 | +0.17 | +0.17 [-0.03, +0.35] |
| spectra-floatlm-1.5b | q4_0/q4_0 | +0.29 | +1.06 | +0.77 [+0.50, +1.04] | +0.50 | +0.73 | +0.23 [-0.18, +0.64] |
| spectra-floatlm-2.4b | q8_0/q8_0 | +0.03 | +0.02 | -0.01 [-0.05, +0.03] | -0.02 | -0.01 | +0.01 [-0.05, +0.07] |
| spectra-floatlm-2.4b | q4_0/f16 | +0.15 | +0.74 | +0.59 [+0.28, +0.92] | +0.37 | +0.33 | -0.05 [-0.46, +0.35] |
| spectra-floatlm-2.4b | f16/q4_0 | +0.05 | +0.10 | +0.05 [-0.05, +0.14] | +0.08 | +0.11 | +0.03 [-0.10, +0.15] |
| spectra-floatlm-2.4b | q4_0/q4_0 | +0.18 | +0.69 | +0.51 [+0.28, +0.75] | +0.39 | +0.57 | +0.18 [-0.18, +0.55] |
| spectra-trilm-1.5b | q8_0/q8_0 | +0.01 | -0.00 | -0.01 [-0.03, +0.01] | +0.03 | +0.02 | -0.00 [-0.04, +0.03] |
| spectra-trilm-1.5b | q4_0/f16 | +0.06 | +0.01 | -0.04 [-0.16, +0.06] | +0.01 | +0.16 | +0.15 [-0.00, +0.31] |
| spectra-trilm-1.5b | f16/q4_0 | +0.06 | +0.07 | +0.01 [-0.04, +0.06] | +0.01 | +0.00 | -0.01 [-0.10, +0.09] |
| spectra-trilm-1.5b | q4_0/q4_0 | +0.11 | +0.17 | +0.06 [-0.06, +0.18] | +0.08 | +0.12 | +0.04 [-0.13, +0.21] |
| spectra-trilm-2.4b | q8_0/q8_0 | -0.01 | +0.00 | +0.01 [-0.01, +0.03] | +0.02 | +0.01 | -0.01 [-0.03, +0.02] |
| spectra-trilm-2.4b | q4_0/f16 | +0.08 | +0.08 | -0.00 [-0.09, +0.08] | +0.04 | +0.06 | +0.03 [-0.12, +0.18] |
| spectra-trilm-2.4b | f16/q4_0 | +0.03 | +0.02 | -0.01 [-0.08, +0.06] | +0.06 | +0.07 | +0.01 [-0.06, +0.09] |
| spectra-trilm-2.4b | q4_0/q4_0 | +0.07 | +0.11 | +0.05 [-0.06, +0.15] | +0.09 | +0.06 | -0.03 [-0.19, +0.12] |

### `catdlia/tenzo-survey-edge2` (2×T4 `split_mode=layer`, 4440.8 с = 1.2336 GPU-сеансових год, коміт `3b46d5d`)

- **Усі 6/6 прогонів (`F16` і `Q3_K_M` для всіх трьох 12B моделей Gemma-3) пройшли V1 (`32/32`) та V2-lite без жодного OOM** (`kv=['CUDA0,CUDA1']`, `splits=[3]`, `fa=4`, `max_abs_dlp=0.0`):
  - `gemma-3-12b-it`: `F16` PPL `21.95/10.98`, `Q3_K_M` `22.46/11.31` (`R(Q3_K_M, q4_0/q4_0)=+0.49 [+0.17, +0.80]` pp; суперадитивна взаємодія проти спільної бази `I=+0.74 [+0.18, +1.27]` pp).
  - `mamaylm-gemma-3-12b-it-v1.0`: `F16` PPL `14.63/7.15` (`R=+0.38 [+0.12, +0.63]` pp), `Q3_K_M` `15.17/7.51` (`R_w_only_vs_q8=+1.13` pp).
  - `lapa-12b-pt`: `F16` PPL `15.43/20.28` (`R=+0.08`), `Q3_K_M` `16.14/21.65` (`R=+0.01 [-0.17, +0.20]` pp; `R_w_only_vs_q8=+0.58` pp).

### `catdlia/tenzo-survey-edge1` (2×T4 `split_mode=layer`, 4679.1 с = 1.2998 GPU-сеансових год, коміт `60eba1a`)

- **Усі 10/10 прогонів (`F16` і `Q3_K_M` для `qwen3-8b-base-nobos`, `llama-3.1-8b`, `mistral-7b-v0.3`, `olmo-2-1124-7b`, `eurollm-9b-instruct`) пройшли V1 (`32/32`) та V2-lite без OOM** (`kv=['CUDA0,CUDA1']`, `splits=[3]`, `fa=4`, `max_abs_dlp=0.0`):
  - `F16` V2-lite PPL: `qwen3-nobos` `15.65/4.45`, `llama-3.1` `14.28/9.00`, `mistral-7b` `10.63/5.44`, `olmo-2` `15.61/7.75`, `eurollm-9b` `14.17/8.87`; поводиться тотожно `Q8_0` (`q4_0/q4_0` `|R| <= 0.14` pp на 4 моделях і `R = +0.93 [+0.17, +1.74]` pp на `qwen3-nobos` проти `+1.17` на `Q8_0`).
  - `Q3_K_M` V2-lite PPL: `qwen3-nobos` `18.04/4.95`, `llama-3.1` `15.03/9.98`, `mistral-7b` `10.92/5.69`, `olmo-2` `16.21/8.65`, `eurollm-9b` `14.86/9.49`. Щодо власної бази `Q3_K_M` ефект KV `q4_0/q4_0` помірний (`R = +0.59 [+0.23, +0.93]` pp на `llama-3.1-8b`, `+0.40` pp на `qwen3-nobos`, `+0.28 [+0.06, +0.48]` на `olmo-2`, `+0.27` на `mistral`, `-0.02` на `eurollm-9b`); проте відносно спільної бази `(Q8_0, f16/f16)` сама квантизація ваг `Q3_K_M` дає сильний мовний розрив `R_w_only_vs_q8 = +1.33..+3.90` pp (у парі з `q4_0/q4_0` `R_both = +1.31..+4.20` pp; на `llama-3.1-8b` слабка суперадитивна взаємодія `I = +0.42 [+0.02, +0.80]` pp).

### `catdlia/tenzo-survey-ml1` (T4×2, 5659.0 с = 1.5719 GPU-сеансових год, коміт `a270bf5`)

- **9/9 моделей пройшли V1 (`48/48` на всіх 6 мовах: `en, uk, bg, pl, cs, de`):** `qwen3-8b-base-nobos`, `olmo-2-1124-7b`, `llama-3.1-8b`, `mistral-7b-v0.3`, `eurollm-9b-instruct`, `spectra-trilm-1.5b`, `spectra-floatlm-1.5b`, `spectra-trilm-2.4b`, `spectra-floatlm-2.4b`. Усі хеші GGUF `Q8_0` побітово збігаються з `core1`/`core1b`/`core3`; усі логі підтверджують `kv_buffer=CUDA0`, `graph_splits=2`, `fa=1`.
- **Ключовий багатомовний результат (`Q8_0`, `q4_0/q4_0`):** усі 9 архітектур зберігають малу шкоду на `flores11` (`rel_EN` від `+0.04%` на `spectra-trilm-1.5b` до `+1.94%` на `qwen3-8b-base-nobos`); навіть за високої токен-інфляції (`olmo-2-1124-7b` `φ_UK=2.95`, `κ_UK=2.35`) розрив лишається біля нуля (`R_UK = +0.06` pp).

### `catdlia/tenzo-survey-ml2` (T4×2, 7027.2 с = 1.9520 GPU-сеансових год, коміт `cebe7d8`)

- **Усі 3 моделі (12B) пройшли V1 (`48/48` на всіх 6 мовах `flores11`, 1×T4 `CUDA0` без 2-GPU fallback):**
  - `gemma-3-12b-it` (побітово тотожний `Q8_0` `889d41ace887`) та `mamaylm-gemma-3-12b-it-v1.0` (`ddc38ae9fed6`) на `flores11` показують малу шкоду (`|rel_EN| <= 0.3%`, `R` у межах `[-0.43, +0.14]` pp).
  - `lapa-12b-pt` (`lapa-llm/lapa-12b-pt`, `b8687549c90a`, заміна поправки A3 з `tokenizer.model` від `lapa-v0.1.2-instruct`): V1 `32/32` (`flores32`) та `48/48` на всіх 6 мовах (`flores11`). **V2-lite PASSED** (`CUDA0`, `splits=[2]`, `fa=8`, `max_abs_dlp=0.0`): `Q8_0` EN PPL `15.44` (`nll=16123.7`, 5891 ток), UK PPL `20.27` (`nll=18643.4`, 6196 ток); `Q4_K_M` EN PPL `15.68`, UK PPL `20.65`. Пройдено повну фазу (а) (`flores32` `Q8_0`+`Q4_K_M`, 8 KV) і фазу (в) (`flores11`, `Q8_0`, 6 мов): `rel_EN < 0.3%`, на UK (`φ=1.052`, `κ=1.156`) `R = +0.07 [-0.10, +0.23]` pp.

## 3b. Попередній прогін E11 (`неповні дані` / `preliminary_incomplete_data`)

> **Важливо:** це **проміжний** запуск [analyze_e11.py](../../scripts/analyze_e11.py) (`status = "preliminary_incomplete_data"`; повний `--final` запуск відбудеться після появи фінальних CSV від T53 `cpu`/`BitNet` та E6/E8 симулятора не пізніше 30.12). Результати збережено у [e11_preliminary.json](e11_preliminary.json) та [e11_cells.csv](e11_cells.csv).

- **Поточне покриття (`625` вхідних клітинок із доступних `table_*.csv`):** критерій `rel_EN >= 1%` виконується для **`33`** клітинок (`qualifying_rel_en_ge_1 = 33`, `excluded_non_positive_rel_l = 0`, `log_ratio_cells = 33`), із них **`14`** належать моделям, яких не було у пререєстрації E11 (`unseen_qualifying = 14`: `qwen3-8b-base` `3`, `qwen3-8b-base-nobos` `10`, `spectra-floatlm-1.5b` `1`). Порівняно з попереднім прогоном (`577`/`30`/`11`) додано rot-off дані A4 (`+48` вхідних клітинок; `+3` qualifying: `qwen3-8b-base-nobos` `q4_0/q4_0`, `q4_0/f16` і `spectra-floatlm-1.5b` `q4_0/q4_0`) та застосовано поправку **E11-A1** (мітки `llama.cpp_cuda_rot_on/off`, `llama.cpp_cpu_rot_on/off`, група `S3_loeo_rot_group`); старі числа лишаються в історії git, це не пост-хок зміна правил.
- **Попередні метрики за правилами [PLAN_E11.md](PLAN_E11.md) (з E11-A1):**
  - **`S1_all`:** `20/33` (`60.6%`) мають `R > 0` із `CI > 0` → **`inconclusive`**; **`S1_unseen`:** `3/14` (`21.4%`) → **`refuted`** (усі три — rot-off клітинки P12d: `qwen3-8b-base-nobos` `q4_0/q4_0`, `q4_0/f16` і `spectra-floatlm-1.5b` `q4_0/q4_0`).
  - **`S2_all` (OLS по `8` моделях, `n_valid_boot = 9954`):** `a = -0.928 [-3.321, -0.437]`, **`b = +1.625 [+0.523, +4.569]`** (`CI > 0` → **`confirmed`**), `c = +0.634 [+0.104, +2.460]`. **`S2_unseen`** (3 моделі: `qwen3-8b-base`, `qwen3-8b-base-nobos`, `spectra-floatlm-1.5b`; `n_valid_boot = 7086`): `a = -0.790 [-0.877, -0.580]`, **`b = +2.893 [+1.114, +3.267]`** → `confirmed`, `c = +0.034 [+0.002, +0.433]`.
  - **`S3_lomo_all` (leave-one-model-out, 8 моделей):** модель зі S2 перемагає нульову модель на **`4/8`** моделей (`50.0%` → **`inconclusive`**; краща на `qwen2.5-0.5b` `0.374 vs 0.804`, `qwen3-8b-base-nobos` `0.236 vs 0.509`, `smollm2-1.7b` `0.895 vs 1.551`, `spectra-floatlm-1.5b` `0.006 vs 0.061`; гірша на `bitnet-b1.58-2b` `0.502 vs 0.474`, `qwen2.5-1.5b` `0.462 vs 0.324`, `qwen2.5-3b` `0.298 vs 0.141`, `qwen3-8b-base` `0.197 vs 0.055`). **`S3_lomo_unseen`:** `2/2` (`qwen3-8b-base` `0.154 vs 0.367`, `spectra-floatlm-1.5b` `0.119 vs 0.320`) → `confirmed`, але це вироджено мала вибірка (2 групи, попередні дані).
  - **`S3_loeo_all` (leave-one-engine-out, 5 рушіїв за E11-A1):** перемагає нульову модель на **`2/5`** рушіїв (`40.0%` → **`refuted`**; виграє на `llama.cpp_cuda_rot_on` `0.170 vs 0.491` і `tenzo.kv_sim` `0.610 vs 0.749`; програє на `llama.cpp_cpu_rot_on` `0.626 vs 0.258`, `llama.cpp_cuda_rot_off` `0.331 vs 0.098` і `tenzo_cpp` `0.502 vs 0.474`).
  - **`S3_loeo_rot_group` (групи `llama.cpp_rot_on` / `llama.cpp_rot_off` / `tenzo.kv_sim` / `tenzo_cpp`, E11-A1):** `2/4` (`50.0%` → **`inconclusive`**; `llama.cpp_rot_on` `0.345 vs 0.591` перемагає, `llama.cpp_rot_off` `0.331 vs 0.098` програє, `tenzo.kv_sim` перемагає, `tenzo_cpp` програє). Rot-off qualifying клітинок лише 3, тож оцінка rot-off у CV вироджено мала.

## 3c. Оцінка доцільності TPU

Повний розбір наведено в [TPU_FEASIBILITY.md](TPU_FEASIBILITY.md). Акселератор Kaggle — `TpuV5E8` (тижнева квота `tpuQuota`: `72000s` = `20.0 год/тиждень`). Зонд `catdlia/tenzo-survey-tpu-probe` (`TpuV5E8`, `timeout_s=3600`, надіслано `2026-12-18 20:20:26 +0200` у `7c34012`) ~**14 год** перебував у статусі `KernelWorkerStatus.QUEUED`, після чого за дорученням власника скасовано о `2026-12-19 10:20:54 +0200` (`CancelKernelSession` → `403`, далі `kaggle kernels delete -y` → `deleted successfully`; `tpuQuota.timeUsed = "0s"`, `timeReserved = "0s"`). Оскільки `llama.cpp` не підтримує TPU, а адаптація `vLLM`/XLA (`prompt_logprobs`) або `HFRunner` під статичні форми `torch_xla` + валідація V1/V2-lite потребує ~24–40 інженерних годин за непередбачуваної черги Kaggle, **висновок — «не варто»** на дедлайн 30 грудня.

## 4. Витрата GPU/TPU-годин

| Ядро | Тип | Статус | Тривалість | GPU-год | TPU-год |
|---|---|---|---:|---:|---:|
| `catdlia/tenzo-survey-core1` | CUDA T4×2 | завершено (3/4; GPU1 pre-A1 V1) | 4387.9 с | 1.22 | 0.00 |
| `catdlia/tenzo-survey-core1b` | CUDA T4×2 | завершено (`llama-3.1-8b` + `hf_v2_probe`) | 2070.7 с | 0.58 | 0.00 |
| `catdlia/tenzo-survey-core2` | CUDA T4×2 | завершено (`gemma-3`, `mamaylm`; `lapa` V2-fail) | 6463.5 с | 1.80 | 0.00 |
| `catdlia/tenzo-survey-core3` | CUDA T4×2 | завершено (`Spectra`+`EuroLLM`+`Qwen3-nobos`+Lapa probe) | 5193.8 с | 1.44 | 0.00 |
| `catdlia/tenzo-survey-ml1` | CUDA T4×2 | завершено (9 моделей × 6 мов `flores11`) | 5659.0 с | 1.57 | 0.00 |
| `catdlia/tenzo-survey-ml2` | CUDA T4×2 | завершено (3×12B `flores11` + `lapa-12b-pt` `flores32`) | 7027.2 с | 1.95 | 0.00 |
| `catdlia/tenzo-survey-edge1` | CUDA T4×2 | завершено (5×{7–9B} `F16` + `Q3_K_M`, 10/10 PASS) | 4679.1 с | 1.30 | 0.00 |
| `catdlia/tenzo-survey-edge2` | CUDA T4×2 | завершено (3×12B `F16` + `Q3_K_M`, 6/6 PASS без OOM) | 4440.8 с | 1.23 | 0.00 |
| `catdlia/tenzo-survey-spectra-tq` v3 | CPU | завершено 4/6 (`1.5B TQ2_0/Q8_0`, `2.4B TQ2_0`; 8-год таймаут CPU) | ~28800 с (останнє збереження 23595.1 с) | 0.00 | 0.00 |
| `catdlia/tenzo-survey-spectra-tq2` | CPU | завершено (2.4B `FloatLM`+`TriLM Q8_0`, V1+V2-lite PASS) | 17754.4 с | 0.00 | 0.00 |
| `catdlia/tenzo-survey-tpu-probe` | TPU v5e-8 (`TpuV5E8`) | у черзі з `2026-12-18 20:20` (~14 год `QUEUED`), скасовано `2026-12-19 10:20:54` | — | 0.00 | 0.00 |
| `catdlia/tenzo-survey-norot1` | CUDA T4×2 | завершено (9 моделей ≤9B, `LLAMA_ATTN_ROT_DISABLE=1`, V1+V2-lite+rot PASS) | 3154.1 с | 0.88 | 0.00 |
| `catdlia/tenzo-survey-norot2` | CUDA T4×2 | завершено (3×12B, `LLAMA_ATTN_ROT_DISABLE=1`, V1+V2-lite+rot PASS) | 2790.0 с | 0.78 | 0.00 |

**Разом використано:** `12.7406 / 20.00` GPU-год (`11.0895 + 0.8761 + 0.7750 = 12.7406`; ліміт E12 + Block 1 A4 — 20.00 GPU-год, окремо тижнева квота Kaggle — 45.00 год), `0.00 / 1.00` TPU-год.

## 5. Decision log

1. Замість редагування спільних файлів T53 створено окремі копії (`llamacpp_score_survey.cpp`, `llamacpp_quant_survey.cpp`, `llamacpp_tok_survey.cpp`, `survey_v1_tokens.py`, `kaggle_push_survey.py`, `kaggle_survey_run.py`, `analyze_survey.py`, `survey_make_ids.py`, `survey_md_tables.py`, `plot_survey.py`).
2. `ggml-cuda` у `llama.cpp v1.2.0` (`7b923e6`) не містить ядер `MUL_MAT` для `GGML_TYPE_TQ2_0` / `TQ1_0`, тому тернарні `TriLM` у `TQ2_0` (разом із контрольними `Q8_0` CPU) проганяються в окремому CPU-ядрі Kaggle (0 GPU-год), тоді як CUDA-пара `TriLM Q8_0` проти `FloatLM Q8_0` іде на T4.
3. Ревізії, розміри й хеші всіх шардів та GGUF фіксуватимуться у `meta.json` і цьому звіті після кожного ядра.
4. **Поправка A1 (`4fd37ba`, до даних `spectra-tq` v3 і `core1b`):** у `llama.cpp v1.2.0` (`src/llama-vocab.cpp`) BPE-словники (`gpt-2`/`default`, `llama3`, `olmo`) типово вмикають `clean_spaces=true`, що видаляє пробіл перед `[?!.,]` у `llama_detokenize()` (вікно 5 EN/UK у FLORES-32 містить `" ."`), хоча `llama_tokenize()` і таблиця токенів 32/32 збігаються з HF. Додано режим `--mode detok_raw` (`llama_token_to_piece` без `clean_spaces`) у `llamacpp_tok_survey.cpp` та `survey_v1_tokens.py`.
5. **Діагностичний прапорець і поправка A2 (до даних `qwen3-8b-base-nobos`, `ml1`, `edge1`):** `hf_v2_probe` підтвердив точну відповідність `llama.cpp` до HF PyTorch `bfloat16` (`ratio = 0.994–1.007` із BOS і `0.998–1.000` без BOS) та довів, що артефакт EN PPL=`30.71` спричинений саме примусовим префіксом `<|endoftext|>` (`151643`, попри `add_bos_token=false`). Збережено `qwen3-8b-base` (`core1`), а для чистої оцінки додано `qwen3-8b-base-nobos` (`bos=-1`) у `core3`, `ml1` та `edge1`.
6. **Відмова V2-lite на `lapa-v0.1.2-instruct` (`core2`) та верифікація на HF (`core3`):** попри успішний V1 (`detok_raw=32/32`), модель видала EN PPL=`75.56` і UK PPL=`779.63` (скори виключено з корпусу). Зонд `hf_v2_probe_lapa-v0.1.2-instruct.json` (через `AutoModelForImageTextToText` у нативному HF PyTorch `bf16` проти `--outtype bf16` `llama.cpp`) підтвердив тотожні значення на вікнах 0–1 (HF `bf16` EN `133.64` / UK `1752.30` проти `llama.cpp` CUDA `130.78` / `1723.78`), довівши, що це властивість самого інструктивного чекпоінта на неформатованій прозі. Також ліміт `trim_log` піднято з 500 до 1500 рядків для 48-шарових моделей.
7. **Поправка A3 (`a270bf5`, до даних `ml1`, `ml2`, `edge1`, `edge2`):** на підставі зонда Lapa зареєстровано заміну `lapa-llm/lapa-12b-pt` (базова модель із побітово тотожним SHA-256 `tokenizer.json`, запозиченням `tokenizer.model` із `lapa-v0.1.2-instruct` для `convert_hf_to_gguf.py`), а також розширено фазу (в) у `ml1` на `eurollm-9b-instruct` і 4 моделі Spectra та фазу (б) у `edge1` на `eurollm-9b-instruct`.
8. **Поправки A4 та E11-A1 (`69357ee`, до будь-яких даних rot off):** за знахідкою T54 про Hadamard-обертання KV у `llama.cpp` pin `7b923e6` зареєстровано повтор rot off (`LLAMA_ATTN_ROT_DISABLE=1`) для всіх 12 валідних моделей survey (`Q8_0`, FLORES-32 EN/UK, 5 KV, 32 вікна); жорсткий гейт перевіряє в кожному лозі `attention rotation force disabled`, `n_rot_k = 0`, `n_rot_v = 0` і в кожному header `rot=na|off`, `n_rot_k=0`, `n_rot_v=0`, `rot_disabled=1`. Виконано `norot1` (9 моделей ≤9B, 0.8761 GPU-год) + `norot2` (3×12B, 0.7750 GPU-год); усі 12/12 пройшли V1, V2-lite, rot-off гейт і мають ті самі `gguf_sha256`, `f16/f16` PPL EN/UK тотожні rot on. P12a–c оцінено окремо для rot off; парне порівняння on/off подано описово. E11-A1 розділяє `llama.cpp` rot on/off у fine-grained LOEO та групі `S3_loeo_rot_group`. Кумулятивний ліміт E12 + Block 1 — 20.00 GPU-год; використано 12.7406.

## 6. Що не можна заявляти

- Числа моделі, для якої V1 або V2-lite не пройшла (`lapa-v0.1.2-instruct` виключено назавжди; у корпусі присутня лише базова заміна A3 `lapa-12b-pt`).
- Вердикти поза закоміченими правилами, на неповних даних або на per-window порівняннях.
- Попередній прогін E11 (`preliminary_incomplete_data`) не можна видавати за фінальні результати S1–S3 до злиття повних таблиць T53 та E6/E8.
- Причинність «bias у QKV → колапс» лише з цього огляду: це кореляція по кількох моделях; механізм перевіряє E6 (Colab-агент).
- Висновки rot off — лише в обсязі A4 (`Q8_0`, FLORES-32 EN/UK, 5 KV-конфігів, 32 вікна, T4, llama.cpp v1.2.0@7b923e6); не поширювати їх на `Q4_K_M`/`Q3_K_M`/`F16`/`TQ2_0` чи `flores11` (там лишаються лише rot on), на інші пристрої або на downstream-задачі. Парне порівняння rot on vs rot off — описове, без причинних чи механістичних тверджень.
- `qwen3-8b-base` (`bos=151643`) — відомий BOS-артефакт A2; він не має rot-off прогону, тож у rot-off вердиктах і порівняннях rot on/off використовується лише чистий `qwen3-8b-base-nobos`.
- Будь-що про задачі — тут лише NLL.

## 7. Історія комітів (`ab4a538..HEAD`)

- `e6a1f7e`: `feat(survey): pre-register E12/E11 plans, generate tokenizer IDs, and add survey/E11 tooling`
- `7c34012`: `chore(survey): add disk-safe pre-quantize, v2lite backend tag, and core1/tpu job specs`
- `afea633`: `chore(survey): add core2, core3, and spectra-tq Kaggle job specs`
- `a23d5be`: `chore(survey): add ml1, ml2, edge1, and edge2 Kaggle job specs`
- `493eeeb`: `fix(survey): skip nvidia-smi in CPU Kaggle mode`
- `4fd37ba`: `e12: pre-data Amendment A1 (detok_raw V1 check for clean_spaces BPE vocabs)`
- `5652880`: `e12: core1 results (Qwen3-8B-Base, Mistral-7B-v0.3, OLMo-2-7B) + core1b spec`
- `df0f04f`: `e12: fix core1b job spec schema`
- `71f6c7a`: `e12: core1b results (Llama-3.1-8B + Qwen3 HF probe) and Amendment A2 (qwen3-8b-base-nobos)`
- `fffdeb5`: `e12: core2 results (Gemma-3-12B-IT, MamayLM v1.0; Lapa V2-lite fail audited) + core3 probe`
- `546f49a`: `survey: ingest core3 results (Spectra, EuroLLM-9B, Qwen3-nobos, Lapa HF probe)`
- `a270bf5`: `survey: PLAN Amendment A3 (lapa-12b-pt substitute, ml/edge extensions) and update job specs`
- `cebe7d8`: `survey: ingest ml1 flores11 results across 9 models and 6 languages`
- `8a9c1c3`: `survey: ingest completed spectra-tq CPU runs and add spectra-tq2 job`
- `60eba1a`: `survey: ingest ml2 results (12B flores11 and lapa-12b-pt)`
- `3b46d5d`: `survey: ingest edge1 F16 and Q3_K_M results across 5 7B-9B models`
- `c9f7538`: `survey: ingest edge2 12B F16 and Q3_K_M results (all GPU phases complete, 11.09 GPU-h)`
- `30c4db1`: `survey: ingest spectra-tq2 2.4B CPU Q8_0 results (all 6 P12f pairs complete)`
- `5c23908`: `survey: add TPU feasibility, preliminary E11 results, figure CSV, and final report`
- *(+ фінальний коміт зі скасуванням TPU-зонда й окремим розділом аудиту `lapa-v0.1.2-instruct` у `SURVEY_REPORT.md` та `TPU_FEASIBILITY.md`)*
- `69357ee`: `survey: pre-data Amendments A4/E11-A1 and rot-off tooling/job specs`
- `4eefb0c`: `survey: move parallel key to top level in norot job specs`
- `5af5bd8`: `survey: ingest norot1 (9 models <=9B, LLAMA_ATTN_ROT_DISABLE=1, 0.88 GPU-h)`
- *(+ ingest-коміт `norot2` (3×12B, 0.775 GPU-год), окремих rot-off вердиктів P12a–P12c, парної таблиці on/off, оновленого E11 за E11-A1 та цього звіту)*

## 8. Питання власнику та відкриті рішення

1. **Заміна Lapa у таблицях статті:** підтвердити використання базової моделі `lapa-llm/lapa-12b-pt` (заміна A3, V1+V2-lite PASS) у трійці `Gemma-3-12B / MamayLM v1.0 / Lapa` разом із короткою приміткою про HF-верифіковану непридатність SFT-чекпоінта `lapa-v0.1.2-instruct` для raw-prose NLL.
2. **TPU-рушій після 30.12:** за оцінкою в [TPU_FEASIBILITY.md](TPU_FEASIBILITY.md) рекомендація — **не варто** (черга `TpuV5E8` ~14 год до скасування і ~24–40 год інженерної роботи для `vLLM`/`torch_xla`); чи варто планувати окремий TPU-бекенд уже після подачі статті (9 січня)?
3. **Фінальний запуск E11 (`--final`):** після завершення прогонів T53 (`llama.cpp` CPU / `BitNet`) та E6/E8 (`tenzo.kv`) до 30 грудня злити їхні `table_*.csv` і запустити `python3 scripts/analyze_e11.py --final` для остаточних вердиктів `S1–S3`.
