# ZOO extra26: моделі з неповним переліком мов у картці (підготовка до запуску 26.12.2026)

Написано 22.12.2026 до будь-яких нових оцінок; частина поправки Z-A1 до [PLAN_ZOO.md](../PLAN_ZOO.md).
GPU-пауза до 26.12 діє: тут лише реєстр, ids і специфікації ядер, жодне ядро не запускалося.

## Склад (6 моделей)

| slug | модель / репозиторій | родина | BOS | примітка |
|---|---|---|---|---|
| `granite-3.3-2b` | Granite 3.3 2B (`ibm-granite/granite-3.3-2b-base`) | IBM Granite | немає (`-1`) | база; картка заявляє 12 мов, з 8 мов ZOO бракує PL, BG, UK, TR, EL |
| `phi-4-mini` | Phi-4-mini (`microsoft/Phi-4-mini-instruct`) | Microsoft Phi | 199999 | лише instruct (бази немає); картка не заявляє BG, EL |
| `aya-expanse-8b` | Aya-Expanse-8B (`adamo1139/aya-expanse-8b-ungated`) | Cohere Aya | 5 | офіційне `CohereLabs/aya-expanse-8b` gated; дзеркало звірено за 4/4 LFS SHA-256; картка не заявляє BG |
| `teuken-7b` | Teuken-7B (`openGPT-X/Teuken-7B-base-v0.6`) | openGPT-X Teuken | 1 | tokenizer.model + `gptx_tokenizer.py` (SentencePiece NFKC), без `tokenizer.json`; картка не заявляє UK, TR |
| `falcon-h1-7b` | Falcon-H1-7B (`tiiuae/Falcon-H1-7B-Base`) | TII Falcon | 1 | гібрид attention+Mamba2 (44 шари, 12 голів, 2 KV, head_dim 128) |
| `mistral-nemo-12b` | Mistral-Nemo-12B (`mistralai/Mistral-Nemo-Base-2407`) | Mistral | 1 | `consolidated.safetensors` — дублікат 5 шардів, ігнорується |

Повні метадані (ревізії, SHA-256 усіх шардів, шари/KV/head_dim, ліцензії, підтримка піна
`7b923e60af99239b876f33c192b736623ab573cf`, RoPE/обертання, BOS): [models.json](models.json).
Усі шість підтримано конвертером і рушієм піна; head_dim кратний 64, rotation_supported=true.
Це окремий додатковий блок поза замороженим складом C/M плану ZOO: вердикти Z1–Z4 і їхні середні він не змінює.

## Вимір

- 8 мов ZOO: `eng` (EN) і `ukr` (UK) рівня 1; `deu`, `bul`, `pol`, `ces`, `tur`, `ell` рівня 2.
- 32 вікна FLORES E13 (T53 A1): ті самі `results/2026-11-24_agent2/H3/flores_windows_meta.json`; сирий текст не комітиться.
- Сітка C: `f16/f16` (na) + 5 квантованих пар (`q8_0/q8_0`, `q8_0/q4_0`, `q4_0/f16`, `f16/q4_0`, `q4_0/q4_0`)
  × обертання `on`/`off`; ваги `Q8_0`; `llama.cpp` pin `7b923e60af99239b876f33c192b736623ab573cf`.
- `n_ctx` — найменше кратне 256, що вміщає найдовше вікно з BOS; зберігається в [ids_meta.json](ids_meta.json).
  Для Teuken ids зроблено через SentencePiece (NFKC); для Granite—без BOS; для решти BOS з `bos_token_id`.
- 32-віконні ids: [ids/](ids/) (6 моделей × 8 мов; лише token ids).

## Підготовлені ядра (запуск з 26.12, не запущені)

| специфікація | slug ядра | моделі / GPU | примітка |
|---|---|---|---|
| [zoo_extra26_pair1.json](../../../notebooks/kaggle_jobs/zoo_extra26_pair1.json) | `tenzo-zoo-extra26-pair1` | Granite 3.3 2B (0), Phi-4-mini (1) | пара на двох T4 |
| [zoo_extra26_pair2.json](../../../notebooks/kaggle_jobs/zoo_extra26_pair2.json) | `tenzo-zoo-extra26-pair2` | Aya-Expanse-8B (0), Teuken-7B (1) | пара на двох T4 |
| [zoo_extra26_falcon.json](../../../notebooks/kaggle_jobs/zoo_extra26_falcon.json) | `tenzo-zoo-extra26-falcon` | Falcon-H1-7B (0) | окремо, гібрид Mamba2+attention |
| [zoo_extra26_nemo.json](../../../notebooks/kaggle_jobs/zoo_extra26_nemo.json) | `tenzo-zoo-extra26-nemo` | Mistral-Nemo-12B (0,1) | `split_mode=layer` на двох T4 |
| [zoo_extra26_hfref.json](../../../notebooks/kaggle_jobs/zoo_extra26_hfref.json) | `tenzo-zoo-extra26-hfref` | CPU (0 GPU-квот): 5 моделей без Nemo | `f16/f16` база проти HF на вікнах 0–1 EN/UK; архітектури Mistral/Llama для Nemo вже перевірено раніше |

Усі GPU-ядра мають `template=notebooks/kaggle_zoo_run.py`, `dataset_sources=["catdlia/tenzo-e13-texts"]`,
`kernel_sources=["catdlia/tenzo-realkv-build"]`, `timeout_s=28800`; після запуску з 26.12 результати
зливаються окремим кроком у цей блок (поточний `zoo_ingest.py` пише в основну теку ZOO). Числа й вердикти — після 26.12.
