# D-A9: як запустити (для агента, що веде Kaggle)

Мета: для шести моделей отримати суми KL форматів ваг llama.cpp проти f16. Правило й склад — `PLAN.md`, розділ 14. **Твоя робота — запустити, перевірити гейти, покласти файли. Чисел KL не читати, висновків не робити.** Починати з 26.12, коли оновиться тижнева квота GPU.

## 1. Підготовка (один раз)

Окремий каталог, щоб нічого не змінювати в чужих. COMMIT — хеш, який дано в листі разом із цим файлом.

```
cd ~/CLionProjects/tenzo-core && git fetch
git worktree add --detach ~/CLionProjects/tenzo-da9 COMMIT
cd ~/CLionProjects/tenzo-da9
```

Далі всі команди звідси. Файлів у цьому каталозі не правити й комітів не робити: ядро бере код саме з COMMIT.

## 2. Проба, дві команди

```
python3 scripts/kaggle_push.py notebooks/kaggle_jobs/bits_da9_smoke_olmo21b.json --dir /tmp/da9/smoke_olmo
python3 scripts/kaggle_push.py notebooks/kaggle_jobs/bits_da9_smoke_gemma34bpt.json --dir /tmp/da9/smoke_gemma
```

Лише англійська, 2 вікна. Перша перевіряє збірку з CUDA, друга — чи Gemma-3-4B працює на двох картах. Обидві мають дати `"pass": true` (розділ 4). Не дали — зупинись і напиши core; основних запусків не роби. Файли проби до результатів **не класти**.

## 3. Основні запуски: одна команда на модель

```
python3 scripts/kaggle_push.py notebooks/kaggle_jobs/bits_da9_olmo21b.json     --dir /tmp/da9/olmo21b
python3 scripts/kaggle_push.py notebooks/kaggle_jobs/bits_da9_qwen317b.json    --dir /tmp/da9/qwen317b
python3 scripts/kaggle_push.py notebooks/kaggle_jobs/bits_da9_eurollm17b.json  --dir /tmp/da9/eurollm17b
python3 scripts/kaggle_push.py notebooks/kaggle_jobs/bits_da9_smollm33b.json   --dir /tmp/da9/smollm33b
python3 scripts/kaggle_push.py notebooks/kaggle_jobs/bits_da9_llama323b.json   --dir /tmp/da9/llama323b
python3 scripts/kaggle_push.py notebooks/kaggle_jobs/bits_da9_gemma34bpt.json  --dir /tmp/da9/gemma34bpt
```

- Одночасно не більше одного GPU-ядра. Перед кожним push: `kaggle kernels list --mine --sort-by dateRun`; працює чуже GPU-ядро — чекати.
- Стан: `kaggle kernels status catdlia/tenzo-bits-da9-olmo21b` (кінцівка — та сама, що в назві файлу).
- **Час, оцінка, не вимір на Kaggle:** сама KL на Colab T4 тривала 24–59 хв на модель; зі збіркою й завантаженням закладати 1–1.5 год на модель, разом 6–9 год GPU і ще до 1 год на проби. Ліміт одного ядра — 6 год.
- Токен Hugging Face не потрібен: EuroLLM береться з нашого приватного датасету `catdlia/tenzo-e13-eurollm`, решта відкрита.

## 4. Забрати й перевірити гейти

```
kaggle kernels output catdlia/tenzo-bits-da9-olmo21b -p /tmp/da9/out_olmo21b
python3 -c "import json,glob;[print(p,json.load(open(p))['gates']['pass'],json.load(open(p))['cublas_compute']) for p in glob.glob('/tmp/da9/out_*/gguf/*/meta.json')]"
```

Має бути `True f32`. Що входить у `pass`: f16 проти f16 дає 0; кількість токенів та сама, що в кеші; NLL проти Hugging Face до 0.5 %; KL(Q8_0) < KL(Q4_K_M) < KL(Q2_K); перерахунок на numpy; усі суми скінченні. У логу є рядок `gates` із цими полями; самих KL за мовами він не друкує.

## 5. Куди класти

Каталог `<модель>.cuda` цілком, лише якщо `pass` = True:

```
mkdir -p ~/tenzo-refs/bits-raw/_da9
cp -r /tmp/da9/out_olmo21b/gguf/olmo-2-1b.cuda ~/tenzo-refs/bits-raw/_da9/
```

Не пройшло — у `~/tenzo-refs/bits-raw/_da9_failed/`, нічого не видаляти. Після кожної моделі короткий лист у `~/CLionProjects/untitled/.agents/run/queue/core_da9_МОДЕЛЬ.txt`: модель, `pass`, тривалість, що було не так.

## 6. Якщо щось не так

| Що сталося | Що робити |
|---|---|
| NaN, `finite: false` | f32, який рятує від переповнення, **уже ввімкнено** в усіх командах. Не повторювати й нічого не міняти: файли в `_da9_failed`, лист core |
| `cublas_compute` не `f32` | запущено не той файл; повторити командою з розділу 3 |
| `out of memory` | не міняти `--groups` і `--gpus`; скопіювати останні 30 рядків логу в лист core |
| Мережа, 5xx, ядро зникло, немає вільного GPU | повторити ту саму команду, до трьох разів |
| Помилка збірки або конвертера | лист core з останніми 30 рядками, далі не йти |
| NLL, токени, порядок форматів не пройшли | не повторювати, лист core |
| Квоти не вистачає | зупинитись після цілої моделі, написати, які готові |

## 7. Чого не робити

- Не відкривати `ntrexgguf_*.csv` і не рахувати нічого з них; не запускати `bits_gguf.py`. Вердикт відкривають один раз, коли готові всі шість.
- Не міняти моделі, ревізії, формати, мови, вікна, арифметику. Не замінювати модель, яка не пройшла.
- Не комітити, не робити push у git, не чіпати інших гілок, ядер і процесів. Не друкувати токенів і вмісту `.env`.

## 8. Після шести (робить core, не ти)

```
cp -r ~/tenzo-refs/bits-raw/_da9/*.cuda results/2026-12-22_support/gguf/      # без log.txt і g0…g5
cd scripts && python bits_gguf.py second ../results/2026-12-22_support/gguf   # вердикт D-A9
python bits_gguf.py all ../results/2026-12-22_support/gguf                    # 12 моделей разом, опис
```
