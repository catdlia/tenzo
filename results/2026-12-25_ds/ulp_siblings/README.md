# ULP-збурення на 32 вікнах: «брати» 4B і опис OLMo/Qra

31.12.2026, гілка `agent2/2026-12-25-ds`. Код за PLAN §27 @66c0093c (31.12 15:38).
Нічого не запускав: запуск — agy після письмової згоди; вердикт відкриває core.

## Файли

- `results/2026-12-25_ds/da17/ulp_perturb_windows.py` — runner на вікно:
  усі 7 рядків (fp + orig u16 + step_alt seeds 0–4) одним пакетом; `--device cuda/cpu`,
  `--windows 0-31`, схема лише `u16`, `skip = off` з `read_ids`, запис `n`, `kl_sum`,
  `nll_fp` на кожен варіант/вікно, атомарне збереження після кожного вікна,
  продовження з місця зупинки (`--fresh` для скидання), кеш знаків очищається після вікна.
  Старі `ulp_perturb_multi.py` і старі результати не змінювались.
- `notebooks/kaggle_ulp_windows.py` — Kaggle-шаблон: фази, у фазі до двох job'ів
  паралельно по одній карті; перед фазами завантажує ваги; пише
  `/kaggle/working/ulp_windows/<model>/<corpus>/windows_ulp.csv` і `meta.json`.
- `notebooks/kaggle_jobs/ulp_siblings_4b_gpu.json` — GPU T4, 5 год, дві фази:
  спершу NTREX для MamayLM-4B і BgGPT-4B (по моделі на карту), потім WMT24++ для обох;
  `legacy32`, ревізії з meta старих даних, `eng,ukr,bul`, 32 вікна.
- `notebooks/kaggle_jobs/ulp_32w_olmo.json`, `ulp_32w_qra.json` — два окремі CPU-ядра:
  OLMo-2-1B і Qra-1b, `fp32`, NTREX, 8 мов, 32 вікна, ті самі 6 варіантів.
- `analyze_ulp_siblings.py` — гейти, потім аналіз; `--selftest`, `--gates-only`, `--root`.
- `gates_old_cache_siblings.json` — результат гейту на старих `windows.csv` (вже виконано):
  `cache_siblings.json` відтворено з максимальною різницею 0 по 54 числах, зокрема
  4B NTREX mean 0.245376 [0.206430, 0.285348].

## Запуск (agy, після письмової згоди)

```bash
python scripts/kaggle_push.py notebooks/kaggle_jobs/ulp_siblings_4b_gpu.json --dir /tmp/opencode/kaggle_ulp_siblings_4b
python scripts/kaggle_push.py notebooks/kaggle_jobs/ulp_32w_olmo.json --dir /tmp/opencode/kaggle_ulp32_olmo
python scripts/kaggle_push.py notebooks/kaggle_jobs/ulp_32w_qra.json --dir /tmp/opencode/kaggle_ulp32_qra
```

Після завершення ядер завантажити їхні output у спільний каталог так, щоб вийшло
`<root>/<model>/<corpus>/windows_ulp.csv` (наприклад `<root>/ulp_windows/...`), і запустити:

```bash
systemd-run --user --scope -q -p MemoryMax=2G \
  python results/2026-12-25_ds/ulp_siblings/analyze_ulp_siblings.py \
    --root <root>/ulp_windows --out <out>/analysis.json
```

Самоперевірка на штучних даних: `python results/2026-12-25_ds/ulp_siblings/analyze_ulp_siblings.py --selftest`
(формула delta, `siblings()`, гейт n/NLL і віконне зведення — PASS).

## Гейти й означення

1. Гейт старих даних: `siblings()` і `bits_support`/`bits_analyze` відтворюють
   `cache_siblings.json` зі старих `windows.csv` (0 розбіжностей).
2. Для кожного нового прогону: `n` у кожному вікні дорівнює старому `windows.csv`;
   `NLL_fp` на вікно збігається зі старим `nfp` відносно ≤ 1e-4.
   `KL` нового оригіналу друкується поруч зі старим, без порогу.
3. Поки гейти не пройдено, ефекти не друкуються (`effects_withheld: true`).

Нові дані мають лише `u16`, тому `delta` у новому аналізі —
`½·log2(KL_мова/KL_eng)` на `u16` (та сама міра, що в першому ULP-тесті).
Гейт старих `cache_siblings.json` використовує стандартний `delta16` зі старої повної
сітки, як у `bits_support.py`. Для 4B: `siblings()`, `B=10000`, зерно й порядок
`A.draws` як у `bits_support.py`; друкує ukr, bul, mean для orig і п'яти зерен.
Для OLMo/Qra: max |Δdelta| за сумами KL 32 вікон, те саме лише для вікна 0
(порівняння з першим тестом) і медіана за окремими вікнами. Вердиктів у коді немає.
