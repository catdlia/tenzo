# Завдання для Colab: біти на мову, моделі 8–14B

План: `PLAN.md` у цьому каталозі (з поправками B-A1 і B-A2). Скрипт для Kaggle і Colab один: `scripts/bits_measure.py`. HF-токен не потрібен: репозиторії відкриті, ревізії закріплено в скрипті.

## 1. Підготовка

```bash
git clone --filter=blob:none https://github.com/catdlia/tenzo.git /content/tenzo && cd /content/tenzo
git checkout b792594862c4aa5147677ef07938246d1240c52b
pip install -q transformers==5.14.1      # torch — той, що в Colab (на Kaggle CPU перевірено 2.11); інших пакунків не треба
export PYTHONPATH=python HF_HOME=/content/hf OUT=/content/bits
```

## 2. Перевірка на картці (кілька хвилин, перед усім іншим)

```bash
python scripts/bits_measure.py --model gemma-2-9b-it --langs eng,ukr --stage flores --max-windows 1 --out /content/smoke
```

Має закінчитись рядком `ALL DONE`. У `/content/smoke/gemma-2-9b-it.legacy32/meta.json`: `eager_max_abs_dlp` ≤ 1e-3, `|eager_mean_kl|` ≤ 1e-8, `peak_gb` — пам'ять.

## 3. Моделі, у цьому порядку

```bash
run() { python scripts/bits_measure.py --out $OUT "$@"; }
R="--levels 8,11,16,23,32 --extra noq --eager-windows 0"
# черга 1: B4
for m in gemma-2-9b-it mamaylm-9b bggpt-9b; do
  run --model $m --langs eng,ukr,pol,bul,deu,ces
  for s in 1 2; do run --model $m --langs eng,ukr,pol,bul $R --rot-seed $s; done
  rm -rf $HF_HOME/hub/models--*          # лише ваги, щойно завантажені в цій сесії
done
# черга 2: решта пулу; для перших трьох ще й 48 вікон
for m in llama-3.1-8b eurollm-9b-it qwen3-8b gemma-3-12b-pt qwen3-14b; do
  S=flores,ntrex; case $m in llama-3.1-8b|eurollm-9b-it|qwen3-8b) S=flores,ntrex,flores48;; esac
  run --model $m --langs eng,ukr,deu,pol,ces --stage $S
  for s in 1 2; do run --model $m --langs eng,ukr --stage $S $R --rot-seed $s; done
  rm -rf $HF_HOME/hub/models--*
done
```

Якщо units закінчуються: спершу відпадають `flores48`, потім обертання 2, потім мови deu, pol, ces, потім моделі з кінця. EN і UK на FLORES і NTREX потрібні для кожної моделі. Скорочення запиши до даних.

- **Відновлення.** Після кожної пари модель–мова з'являються `$OUT/<модель>.legacy32[.rot1|.rot2]/<корпус>_<мова>.{npz,csv}` і оновлюється `meta.json`. Поверни `$OUT` на місце й запусти ту саму команду: готове
  пропускається. `lstar.json` не стирай: це L* правила B3, записаний до читання NTREX.
- **Не вистачає пам'яті:** `--rows 9`, далі `--rows 5` (більше пакетів, у кожному менше схем), потім `--chunk 32`.

## 4. Пам'ять і час

На A100 ще не міряно; це оцінка. Ваги bf16 плюс вкладення у fp32: 9B — близько 22 ГБ, Gemma-3-12B — 28 ГБ, Qwen3-14B — 33 ГБ; зверху 2–6 ГБ на пакет із 19 рядків (найдовші вікна UK у Qwen3 — понад 500 токенів). Для 12B і
14B одразу став `--rows 9`. Час за FLOP: 1–2 години на модель 9B разом з обома обертаннями. Після першої пари онови оцінку за `seconds` у `meta.json`.

## 5. Точність

Режим `legacy32` (типовий): ваги в пам'яті bf16, усі обчислення (лінійні шари, K, V, увага, softmax) fp32, log-softmax і KL fp64, TF32 вимкнено. Усі ці репозиторії зберігають ваги у bf16, тож це те саме обчислення, що повний
fp32. Перевірено заздалегідь: Qwen3-0.6B (bf16) — криві `legacy32` і fp32 однакові до друкованих знаків. OLMo-2-1B (fp32 на диску, тобто справжнє округлення ваг), 4 вікна: delta(16) змінилась на 0.024 біта, delta(8) на 0.070,
delta(4) на 0.044. Мій допуск 0.03 для L=8 і L=4 не виконано, але повтори з шумом 1e-7 без жодної зміни точності самі дають розкид delta(16) 0.07 (`gate_g5_4windows.json`, `replicates_4windows.json`).

## 6. Чи добрий результат

У `meta.json` для кожної пари: `eager_max_abs_dlp` ≤ 1e-3 і `|eager_mean_kl|` ≤ 1e-8 (в `.rot`-прогонах порожні — так і має бути). У CSV: схема `fp` має kl_sum = 0; `noq` щонайменше в 1000 разів менша за `u16`; `u4` щонайменше в 100
разів більша за `u256`. Велика KL чи немонотонна крива — не привід перезапускати чи викидати модель.

## 7. Куди віддати

- npz (по токенах) у git не йдуть. Поклади весь `$OUT` на ноут у `~/tenzo-refs/bits-raw/_colab/bits/` (ті самі назви каталогів); далі аналіз роблю я.
- У git, у свою гілку: `*.csv`, `meta.json`, `lstar.json` (разом кілька МБ); sha256 кожного npz уже є в `meta.json`.

## 8. Друга черга: заявлені мови й пари «база → адаптація» (додано 22.12, 09:05; план `../2026-12-22_support/PLAN.md`)

Черга розділу 3 йде першою. Потрібен новіший коміт (нові моделі, ids, множник логітів Granite); старі каталоги `$OUT` лишаються чинними, метрика та сама:

```bash
cd /content/tenzo && git fetch -q && git checkout 7639d9c9cbe2721ac7723c3b6299deff3771729a
D="--stage ntrex --no-lstar --levels 8,11,16,23,32,64 --extra noq,q4_0"
# 1) моделям черги 1 і Llama-3.1-8B бракує двох мов (EN, UK, DE, PL, CS, BG уже є; для Llama додай bul)
for m in gemma-2-9b-it mamaylm-9b bggpt-9b; do run --model $m $D --langs tur,ell; done
run --model llama-3.1-8b $D --langs bul,tur,ell
# 2) нові моделі, усі 8 мов, у цьому порядку
for m in pllum-8b krikri-8b granite-3.3-8b mistral-7b bielik-7b leolm-7b meltemi-7b; do run --model $m $D; rm -rf $HF_HOME/hub/models--*; done
```

Mistral-7B, Bielik-7B і LeoLM-7B, можливо, раніше порахує Kaggle (ядро `tenzo-bits-sup4`): перед ними глянь, чи є їхні каталоги в `results/2026-12-22_support/data/`. Пам'ять на модель 7–8B: ваги 16 ГБ, з пакетом близько 20–25 ГБ (не міряно);
найдовші вікна — грецька, до 1350 токенів, за нестачі `--rows 5`. Ознаки доброго результату ті самі (розділ 6), лише без `u4` і `u256`: перевір, що `u8` більша за `u64`. Немає: Teuken-7B (ids ще не зроблено), Aya-Expanse-8B (закритий доступ).

READY
