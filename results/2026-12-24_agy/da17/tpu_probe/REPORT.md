# Звіт про пробу Kaggle TPU для D-A17

- **Вердикт:** **ЗАКРИТО (НЕГАТИВНИЙ, БЕЗ ПОВТОРНИХ СПРОБ)**
- **Жорстка межа:** `2026-12-30 12:00 EET` (`agy_26_tpu.txt`, `agy_27_freeze.txt`, ліміт прогнозу на пару `4b` — `≤ 48.0 год`)
- **Статус коду проби:** `agent2/2026-12-25-ds @ c6e22e18610abe283fb643a0e98269a6e860ca45` (`scripts/da17_tpu_probe.py`, `sha256 = 09de8da170127bc676bb2dbe5b49f80788c070f7a80185c7207c17e192312f51`)

## Причина закриття

Мінімальне ядро перевірки TPU-середовища `catdlia/tenzo-da17-tpu-env-probe` (`TpuV5E8`, `enable_tpu: true`, `enable_gpu: false`) поставлено в чергу `2026-12-29 16:21 EET`. Станом на `2026-12-30 12:02:17 EET` (**19 год 41 хв** очікування) ядро лишалося в статусі `KernelWorkerStatus.QUEUED` і жодного разу не отримало TPU-воркер.

Оскільки TPU-воркер не виділився до жорсткої межі `2026-12-30 12:00 EET`, перевірки 1–4 на TPU не виконувались. Згідно з `agy_26_tpu.txt` і `agy_27_freeze.txt`, пробу закрито без повторних спроб; зависле ядро `catdlia/tenzo-da17-tpu-env-probe` видалено (`Kernel catdlia/tenzo-da17-tpu-env-probe deleted successfully`, подальший `status` повертає `Permission 'kernels.get' was denied`).

## Паралельна CPU-підготовка та перевірка

Код `scripts/da17_tpu_probe.py` перевірено незалежно на CPU:

- Локальний `--selftest --backend cpu`: **`24/24 PASS`**.
- Одноразовий запуск на Kaggle CPU (`catdlia/tenzo-da17-cpu-ref`, `1540.13 s`, `torch 2.11.0+cpu`, `transformers 5.20.2`, `unsloth/gemma-3-4b-pt` rev `52aba93981c6ad7712b030eb6dd496ece1d279d6`, режим `legacy32`):
  - **Перевірка 1 (`fp |ΔNLL| ≤ 0.005`):** PASS — `flores_eng_w0`: `9.49e-7` (`n=162`), `flores_ukr_w0`: `4.00e-7` (`n=256`).
  - **Перевірка 2 (`u16/u8 KL ratio ∈ [0.75, 1.35]`):** PASS — `flores_eng_w0`: `u16=0.9884`, `u8=0.7890`; `flores_ukr_w0`: `u16=1.1182`, `u8=1.0648`.
  - **Перевірка 3 (жадібний переклад 4 речень `fp`, `max_new_tokens=32`):** PASS — еталон знято (`token_lens = [28, 27, 32, 32]`, `prompt_lens = [509, 510, 529, 510]`, `341.75 s`). Сирі тексти й масиви токенів у репозиторій не комітяться.
  - **Перевірка 4 (швидкість, лише CPU-орієнтир):** FAIL (очікувано на CPU) — `fp = 2.595 s/step`, `u8 = 2.606 s/step`, прогноз `projected_4b_hours_worst_with_prefill = 387.64 год`.

## Витрачені ресурси

- Kaggle GPU: **`0.0 год`**
- Kaggle TPU: **`0.0 год`**
- Colab: **`0 сесій`**
- Робочі ядра `catdlia/tenzo-da17-one-notebook-smoke` і `catdlia/tenzo-da17-cpu-ref` не видалялись.

Детальні метрики без сирих текстів і масивів токенів: `cpu_precheck_metrics.json`.
