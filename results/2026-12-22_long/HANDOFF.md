# long: передача, 24.12

## Стан
| Що | Стан | Де |
|---|---|---|
| Частина 1, довжина, 5 родин | закрито: L1 і L2 «невизначено» | LENGTH.md, part1.json |
| «Ліки» на Qwen3-4B (L-A5) | закрито, critic перерахував | CURE.md, cure.json |
| Рецепт на Llama-3.1-8B (L-A8) | закрито: перевірка про рецепт нічого не каже | CURE_LLAMA.md |
| Голка, L3 і L4 | **2 моделі з 3, вердикту немає** | NEEDLE.md |
| T6, q8_0, q4_0.norot, q5_1, частина 3 | не рахувалось | PLAN.md, журнал |

Перерахунок частини 1, CURE_LLAMA і NEEDLE доручено critic.

## Лишилось: голка Gemma-3-4B, f16 і q4_0, Kaggle 2 × T4
Коли: після 26.12 і D-A9 (черга core), до заморозки 3.01. Темп на T4 не міряно; на L4 дві умови Qwen2.5-7B брали ~1.6 год. Режим `run` у `kaggle_engine.py` на T4 ще не запускався: глянути перші рядки журналу.

З кореня цього дерева (гілка запушена). Збірка `catdlia/tenzo-long-build75` готова.
```bash
python scripts/kaggle_push.py notebooks/kaggle_jobs/long-needle-gemma.json --dir /tmp/kj_long_gemma
kaggle kernels status catdlia/tenzo-long-needle-gemma
kaggle kernels output catdlia/tenzo-long-needle-gemma -p ~/tenzo-refs/long-raw/kaggle-needle-gemma
```

Потім:
```bash
PY=/home/illia/CLionProjects/untitled/.venv/bin/python
N=~/tenzo-refs/long-raw/l4needle; K=~/tenzo-refs/long-raw/kaggle-needle-gemma
# ті самі контексти, що готувались на L4 (у кожній смузі лише свої мови)
for i in 0 1; do (cd $K/lane$i/gemma-3-4b.main.8192 && sha256sum -c --ignore-missing) < results/2026-12-22_long/data/needle_gemma-3-4b_l4prep.sha256; done
D="$N/llama-3.1-8b.main.8192 $N/qwen2.5-7b.main.8192 $K/lane0/gemma-3-4b.main.8192 $K/lane1/gemma-3-4b.main.8192"
$PY scripts/long_needle_analyze.py $D --mk-only gemma-3-4b --out results/2026-12-22_long/needle.json
$PY scripts/long_needle_check.py --dirs $D --cond q4_0 --mk-only gemma-3-4b --tok \
  llama-3.1-8b=$HOME/tenzo-refs/hf-e13/unsloth__Meta-Llama-3.1-8B/tokenizer.json \
  qwen2.5-7b=$(ls $HOME/.cache/huggingface/hub/models--Qwen--Qwen2.5-7B/snapshots/*/tokenizer.json | head -1) \
  gemma-3-4b=$HOME/tenzo-refs/hf-e13/unsloth__gemma-3-4b-pt/tokenizer.json
# обов'язково за поправкою від 24.12: те саме без Qwen2.5 (на підлозі). Опис, не вердикт.
$PY scripts/long_needle_analyze.py $N/llama-3.1-8b.main.8192 $K/lane0/gemma-3-4b.main.8192 $K/lane1/gemma-3-4b.main.8192 --mk-only gemma-3-4b --out results/2026-12-22_long/needle_nofloor.json
```
- Обидві смуги передаються разом: скрипти самі склеюють мови однієї моделі (перевірено на Llama, розділеній надвоє).
- Для Gemma токенізатор pt (інструкт-версії локально немає); другий оцінювач має дати 0 розбіжностей, інакше взяти токенізатор `unsloth/gemma-3-4b-it`.
- Перед вердиктом: у `run.json` обох смуг G-E1 тотожний, типи f16/f16 і q4_0/q4_0, обертання ввімкнене для q4_0, розбиття графа однакові.
- Якщо Gemma на підлозі (зберігає < 25 %), діє поправка від 24.12: такі моделі показуються окремо.

Після прогону: `scores.csv`, `run.json`, ключі й хеші сирих файлів Gemma покласти в `data/needle_gemma-3-4b/`, у `NEEDLE.md` дати L3 по кожній моделі та вердикти L3 і L4, комітити й запушити.

## Дані поза git
`~/tenzo-refs/long-raw/`: `l4/` (масиви частини 1, усі п'ять моделей; звірено з `data/*/npz.sha256`), `l4needle/` (голка й рецепт на Llama), `modal/` («ліки» Qwen3), `l4all/` (повна копія другої машини, 239 файлів за хешами), `colab/` і `long/` (проміжні копії та збірки, у вердикти не йдуть). Машину tenzo-l4 видаляють 24.12 близько 16:30; мої процеси там зупинені, мої ваги прибрані.
