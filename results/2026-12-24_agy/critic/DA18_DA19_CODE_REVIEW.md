# Рецензія коду D-A18 і D-A19 (`e052df8c`, `agent2/2026-12-25-ds`)

**Дата:** 25.12.2026  
**Файли:** `scripts/bits_da18_da19.py`, зміни `scripts/bits_da16.py::measure_model`  
**План:** `PLAN.md` §22 (поправки `9256d9e5`) і §23 (`4def9333`)  
**Локальний selftest:** `python3 scripts/bits_da18_da19.py selftest` (з чистого `git archive e052df8c`) — **`PASS (13/13 checks)`**, проте тести лише на синтетичних CSV не ловлять жодної з реальних вад сумісності/рантайму нижче.

## Вердикт: **`НЕ ЗАПУСКАТИ`** до виправлення 6 блокуючих вад і повторної перевірки.

---

## Що зроблено правильно
- `no_anchor_effect` (`0.5 * log2(KL_base / KL_model)` при `u16`, без обрізання, парний бутстреп за 32 вікнами, `default_rng(0)`).
- Логіка NLL-гейту D-A18 (pretrained `eng` < instruct `eng`; модель `taught` < instruct `taught` і < sibling `taught`).
- Gate-first ранній вихід у `verdict_a18` (жодних чисел при провалених гейтах).
- Порядок правила §15 у `verdict_rot` (`hi < 0.12` перевіряється першим) і зведення стійкості по корпусах.

---

## 6 блокуючих вад

### Баг 1 (критичний): чужий токенізатор `llama3` для Gemma-2 і Mistral
- `bits_da18_da19.py::measure_cmd` (р. 53–58) викликає `D16.measure_model`, у якому жорстко зашито `BM.read_ids(corpus, "llama3", lang, 0)` (`bits_da16.py:512`).
- Для D-A18 і D-A19 9B потрібні `gemma2` ids (інакше Gemma-2 мовчки міряється на сміттєвих IDs Llama-3 із чужим BOS).
- Для D-A19 7B потрібні `mistral` ids (словник 32 000 → негайний CUDA OOB краш на IDs Llama-3 до 128 255).
- **Виправлення:** найкраще міряти безпосередньо через `scripts/bits_measure.py` (додавши `"gemma-2-9b": ("unsloth/gemma-2-9b", "9145841c...", "gemma2", "Gemma-2", 0)` у `BM.MODELS`), який уже має правильний `ids_group` із перевіркою sha256, `--rot-pre`, `--rot-seed`, `--no-lstar`, `--rows` і атомарний resume по `(corpus, lang)`; або обов'язково передавати `ids_group` у `measure_model`, записувати його в `meta.json` і перевіряти у вердиктах.

### Баг 2 (критичний): несумісність схеми з реальними даними `bits_measure.py` та `rot 0` 7B у репо
Реальний `rot 0` для 7B на L4 (`results/2026-12-22_support/data/{bielik,leolm}-7b.legacy32/`):
- `windows.csv` має колонки `corpus,variant,lang,partner,scheme,window,n,kl,dh,ek,ev,top1,nfp,nq` (`kl` замість `kl_sum`, додатний `nfp = -lp_fp_sum` замість `lp_fp_sum`, без `p2_sum`) → `D16.load_windows` падає з `KeyError: 'kl_sum'`.
- Сирі теки `bits_measure.py` містять окремі `<corpus>_<lang>.csv`, а не спільний `windows.csv`.
- `meta.json` від `bits_measure.py` зберігає `rot_pre`/`rot_seed` в `args`, `eager_max_abs_dlp` — всередині `runs[f"{corpus}_{lang}"]` (через це `m.get("eager_max_abs_dlp", 0.0)` повертає `0.0` і **мовчки обходить eager-гейт**!), а `gpu_name` на верхньому рівні відсутнє (є лише `info.gpus`), через що `_hw(m)` завжди ламається при порівнянні `rot 0` від `bits_measure.py` із `rot 1/2` від `D16.measure_model`.
- Для 7B `rot 0` міряно на RunPod L4 (`torch 2.14.1+cu130`, `transformers 5.14.1`), а `rot 1/2` підуть на Colab L4: потрібно вимагати однаковий `(gpu, torch, transformers)` для `rot 1` і `rot 2` (і для всіх 3 обертань 9B в одній сесії), однаковий тип карти (`NVIDIA L4`) для 7B `rot 0/1/2`, а відмінність версій `torch`/`transformers` проти `rot 0` 7B логувати окремо.
- **Виправлення:** уніфікований завантажувач (підтримка `<corpus>_<lang>.csv`, компактного `windows.csv` із `variant == "a"`, `kl` та `lp = -nfp`, і `D16` `windows.csv`) + уніфікований парсер `meta.json` (вимагати `eager_max_abs_dlp` із верхнього рівня або `max` по всіх потрібних `runs[f"{corpus}_{lang}"]`, падати якщо поля немає; читати `rot_pre`/`rot_seed` з `args` або верхнього рівня).

### Баг 3 (критичний): OOM на L4 через 7 рядків за раз і невідповідність `memory_probe`
- `D16.measure_model` ганяє всі 7 рядків (`fp` + `u8..u64`) в одному батчі без `--rows` (навіть `bielik-7b` при `--rows 5` брав 21.37 ГБ на L4; 9B із 7 рядками на 719 токенах гарантовано OOM на L4).
- Натомість `memory_probe` (р. 299) тестує лише **2 рядки** (`["fp", "u16"]`): проба може пройти на L4, а реальний вимір впаде з OOM через години роботи.
- **Виправлення:** використовувати `bits_measure.py --rows ...` (або додати `--rows` у `measure_model`) і проганяти `memory_probe` точно з тим самим числом рядків `--rows`, що й у вимірі.

### Баг 4 (критичний): хибна формула `max_abs_diff_vs_rot0`, відсутні гейти мов/токенів і зламаний фільтр `"L4"` у `verdict_rot`
- р. 263: `np.max(np.abs(effs[k]["boot_mean"] - effs["0"]["boot_mean"]))` бере максимум по 10 000 випадкових вибірках бутстрепу (викид хвоста, що росте з `B`), замість `|eff_point(k) - eff_point(0)|` (рядок 0) і `max_{k ∈ {1,2}} |eff_point(k) - eff_point(0)|` (поруч можна друкувати CI різниці).
- р. 228: `if lang in w:` мовчки пропускає відсутню мову замість провалу гейту (далі `KeyError` уже після `gates: PASS`).
- У `verdict_rot` взагалі немає гейту рівності токенів `n` по вікнах між `mA`/`mB` та між `rot 0, 1, 2`.
- р. 237: `"L4" not in str(h[0])` пропускає **`NVIDIA L40S`** (`"L4" in "NVIDIA L40S"` є `True`!). Перевіряти точну назву (`"NVIDIA L4"` / `"L40" not in g`).

### Баг 5 (блокуючий у `verdict_a18`): `KeyError` на відсутніх моделях і неповна звірка `instruct` проти L40S
- Немає перевірки `set(dirs.keys()) == set(A18_MODELS)` на вході.
- р. 116 не перевіряє `("pretrained", "wmt24pp") in loaded` та наявність `eng`/`ukr`/`bul` перед викликом `nll_corpus` → `KeyError` замість чистого провалу гейту.
- За §22 (поправка 2): якщо вердикт проти `instruct` на L4/A100 відрізняється від L40S, друкувати обидва однаково помітно (зараз звіряється лише `sibling 9B` із `cache_siblings.json`, а не `verdicts_inst` проти L40S). Додати `verdicts_inst` у вивід і точне формулювання §22 для випадку відсутності спаду проти `pretrained`.

### Баг 6 (прогалина в `selftest`)
Додати CPU-тести:
- реальної роботи `BM.ROT_PRE = 0, 1, 2` (три різні ортогональні матриці `R @ R.T ≈ I`);
- завантаження реальної схеми `results/2026-12-22_support/data/bielik-7b.legacy32` (компактний `windows.csv` + `meta.json` із `runs[*].eager_max_abs_dlp`, включно з тестом зіпсованого `runs["ntrex_eng"]["eager_max_abs_dlp"] = 0.01`);
- відсутньої мови та різних токенів `n` у `verdict_rot`;
- відхилення `NVIDIA L40S` у 7B гейті.
