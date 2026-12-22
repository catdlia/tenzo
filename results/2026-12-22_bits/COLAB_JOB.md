# Завдання для Colab: біти на мову, моделі 8–14B

План: `PLAN.md` у цьому каталозі. Скрипт один і той самий для Kaggle і Colab: `scripts/bits_measure.py`. HF-токен не потрібен: усі репозиторії відкриті, ревізії закріплено в скрипті.

## Підготовка

```bash
git clone --filter=blob:none https://github.com/catdlia/tenzo.git /content/tenzo && cd /content/tenzo
git checkout COMMIT_TO_USE
pip install -q transformers==5.14.1        # torch — той, що в Colab; на Kaggle перевірено 2.11
export PYTHONPATH=python HF_HOME=/content/hf
```

## Команди, у цьому порядку

Спершу B4 (три моделі на базі Gemma-2), спершу мови, від яких залежать правила:

```bash
for m in gemma-2-9b-it mamaylm-9b bggpt-9b; do
  python scripts/bits_measure.py --model $m --langs eng,ukr,pol,bul --out OUT && rm -rf $HF_HOME/hub/models--*
done
for m in qwen3-8b llama-3.1-8b eurollm-9b-it gemma-3-12b-pt qwen3-14b; do
  python scripts/bits_measure.py --model $m --langs eng,ukr,deu --out OUT && rm -rf $HF_HOME/hub/models--*
done
```

`rm` стирає лише щойно завантажені ваги на диску Colab. Решта мов (`--langs` без обмеження, 8 мов) — після всіх моделей, якщо лишились units: та сама команда без `--langs`; готові пари пропускаються.
Кожна команда сама рахує FLORES (18 схем і KIVI), записує `lstar.json` і лише потім NTREX.

- **Зупинка й відновлення.** Файли з'являються після кожної пари модель–мова (`OUT/<модель>.legacy32/<корпус>_<мова>.{npz,csv}`, `meta.json`). Скопіюй `OUT` назад і запусти ту саму команду: готове пропускається.
- **Не вистачає пам'яті:** `--rows 9`, далі `--rows 5` (більше пакетів по стільки схем; на результат не впливає), потім `--chunk 32`.

