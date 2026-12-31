# ULP-збурення на 32 вікнах: «брати» 4B і опис OLMo/Qra

31.12.2026, гілка `agent2/2026-12-25-ds`. Код за PLAN §27 @d6223d6e (виправлення 15:54).
Нічого не запускав: запуск — agy після письмової згоди; вердикт відкриває core.

## Файли

- `results/2026-12-25_ds/da17/ulp_perturb_windows.py` — runner:
  `--device cuda/cpu`, `--windows 0-31`, `--levels` (4B: `8,11,16,23,32,64`;
  CPU: `16`/`u16`), `skip = off` з `read_ids`; пакет — fp + orig + 5 `step_alt`
  одного рівня (7 рядків), зерно те саме на всіх рівнях; пише `n`, `kl_sum`,
  `nll_fp` на кожен варіант/рівень/вікно; атомарне збереження після кожного пакета;
  вікно готове лише коли є всі рівні й варіанти; продовження з місця зупинки;
  кеш знаків очищається після кожного пакета.
- `notebooks/kaggle_ulp_windows.py` — Kaggle-шаблон: фази, паралельно по одній карті;
  пише `/kaggle/working/ulp_windows/<model>/<corpus>/windows_ulp.csv` і `meta.json`.
- `notebooks/kaggle_jobs/ulp_siblings_4b_gpu.json` — T4, 5 год, дві фази:
  спершу NTREX для MamayLM-4B і BgGPT-4B (по моделі на карту), потім WMT24++ для обох;
  `legacy32`, ревізії з meta, `eng,ukr,bul`, 32 вікна, рівні 8,11,16,23,32,64.
- `notebooks/kaggle_jobs/ulp_32w_olmo.json`, `ulp_32w_qra.json` — два окремі CPU-ядра:
  OLMo-2-1B і Qra-1b, `fp32`, NTREX, 8 мов, 32 вікна, лише u16 (міра першого тесту).
- `analyze_ulp_siblings.py` — гейти й аналіз; `--selftest`, `--gates-only`, `--root`.
- `gates_old_cache_siblings.json` — гейт на старих `windows.csv`: `cache_siblings.json`
  відтворено з `max_abs_diff=0.0` по 54 числах (4B NTREX mean 0.245376 [0.206430, 0.285348]).

## Запуск (agy, після письмової згоди)

```bash
python scripts/kaggle_push.py notebooks/kaggle_jobs/ulp_siblings_4b_gpu.json --dir /tmp/opencode/kaggle_ulp_siblings_4b
python scripts/kaggle_push.py notebooks/kaggle_jobs/ulp_32w_olmo.json --dir /tmp/opencode/kaggle_ulp32_olmo
python scripts/kaggle_push.py notebooks/kaggle_jobs/ulp_32w_qra.json --dir /tmp/opencode/kaggle_ulp32_qra
```

Після завершення завантажити output ядер у спільний каталог так, щоб вийшло
`<root>/<model>/<corpus>/windows_ulp.csv`, і запустити:

```bash
systemd-run --user --scope -q -p MemoryMax=2G \
  python results/2026-12-25_ds/ulp_siblings/analyze_ulp_siblings.py \
    --root <root>/ulp_windows --out <out>/analysis.json
```

Самоперевірка: `python results/2026-12-25_ds/ulp_siblings/analyze_ulp_siblings.py --selftest`
(формула, `siblings()`, гейт n/NLL, синтетичне віконне зведення, а також **orig зі старих
`windows.csv`, поданий через новий шлях аналізу, дає cache_siblings 4B NTREX
0.245376 [0.206430, 0.285348]** — PASS).

## Гейти й означення

1. Спільний гейт старих даних: `cache_siblings.json` зі старих `windows.csv` (0 розбіжностей).
2. Окремі гейти й окремі виводи для груп: `4b_ntrex` (обидві моделі), `4b_wmt24pp`
   (обидві моделі), `olmo`, `qra`. Провал однієї групи не блокує й не відкриває інших.
   У групі 4B гейт вимагає всі 6 рівнів і всі 6 варіантів; `n` у кожному пакеті
   дорівнює старому `windows.csv`; `NLL_fp` відносно ≤ 1e-4 у кожному пакеті;
   `KL` нового оригіналу друкується поруч зі старим, без порогу.
3. Поки гейт групи не пройдено, її ефекти не друкуються (`effects_withheld: true`).

4B: вирішує **`delta16`** (перетин на сітці 8,11,16,23,32,64) через `BS.delta16` і
`siblings()`, той самий бутстреп; `½·log2(KL_мова/KL_eng)` на u16 друкується поруч із
підписом, без вердикту. CPU OLMo/Qra лишаються на u16 з `½·log2`. Вердиктів у коді немає.
