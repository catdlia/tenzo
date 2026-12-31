# Незалежний перерахунок потужності проби D-A17, пара 9B

31.12.2026, гілка `agent2/2026-12-25-ds`. Відповідь на лист core `ds_core_67.txt` (31.12 16:53).
Дані: `~/tenzo-refs/bits-raw/_colab_da17c_00ad1fe7_9b/9b/dev/gemma-2-9b-it/{fp,u16,u8}/{ukr,bul}/outputs.jsonl`.

## Що бачив наперед

До власних чисел відкривав лише `manifest.sha256` (`sha256sum -c` — усі 18 файлів OK)
і список/розміри файлів. `power_9b.json`, `pair_meta.json`, `logs/*`, `da17_probe/` і
числа 9B у PLAN не відкривав, доки власний `recount_power_9b.json` не був записаний.

## Код і метод

- Власний код: `results/2026-12-25_ds/da17/recount_power_9b.py` (копія методу 7B,
  не імпортує `scripts/bits_da17.py`).
- Підпис міри: `chrF++ (sacrebleu 2.6.0, word_order=2, beta=2)`; `--selftest`:
  76.154461 vs 76.154461.
- Потужність: парний бутстреп за правилом §21 / §23, власне зерно `20261231`,
  окремо для u16/u8, `b_outer = b_inner = 1000`, цільовий n = 1012, поріг 0.8;
  CPU, `MemoryMax=2G`, один процес.

## Точки й chrF++ fp

| Схема | Мова | chrF++ fp (моє) | chrF++ fp (core) | Втрата chrF++ (моє = core) |
|---|---|---:|---:|---:|
| u16 | ukr | 53.1175467570 | 53.12 | 0.07599841278291564 |
| u16 | bul | 60.5439095347 | 60.54 | 0.12123179717163168 |
| u8 | ukr | 53.1175467570 | 53.12 | 0.2460625828823666 |
| u8 | bul | 60.5439095347 | 60.54 | 0.26736882115125127 |

Точкові втрати й пер-реченнєвий розкид збіглися з core до цифр; `chrF++ fp`
збігається з `pair_meta.json` і `da17_probe/probe_loss.csv` (округлення до 2 знаків).

Описові 95 % інтервали втрати (парний бутстреп, 2000, моє зерно):
- u16: ukr [−0.1149, 0.2702], bul [−0.0690, 0.3012];
- u8: ukr [−0.0193, 0.5252], bul [−0.0376, 0.5631].
(У core інше зерно, межі трохи інші; на потужність не впливає.)

## Потужність: моє проти core

| Схема | Моя потужність (1000×1000) | core `power_9b.json` (400×400) | Моє per-lang (ukr/bul) | core per-lang (ukr/bul) |
|---|---:|---:|---:|---:|
| u16 | 0.0070 (7/1000) | 0.0075 (3/400) | 0.053 / 0.072 | 0.055 / 0.065 |
| u8 | 0.0090 (9/1000) | 0.0175 (7/400) | 0.105 / 0.109 | 0.100 / 0.115 |

Розбіжності в межах шуму бутстрепу (400 vs 1000 зовнішніх наборів, різні зерна).
Висновок однаковий: **потужності немає** (0.007–0.018 проти порога 0.8), тож
вердикт проти порога не розходиться.

`N_needed` (моє, 3.21): u16 ukr 97 576, bul 39 273, joint 97 576; u8 ukr 19 657,
bul 19 240, joint 19 657.

## Відтворення

```bash
PYTHONPATH=/tmp/opencode/pylibs python results/2026-12-25_ds/da17/recount_power_9b.py --selftest
PYTHONPATH=/tmp/opencode/pylibs systemd-run --user --scope -q -p MemoryMax=2G \
  python results/2026-12-25_ds/da17/recount_power_9b.py \
    --data-root /home/illia/tenzo-refs/bits-raw/_colab_da17c_00ad1fe7_9b/9b \
    --flores /tmp/opencode/da17_7b_recount/flores/flores200_dataset \
    --seed 20261231 --out results/2026-12-25_ds/da17/recount_power_9b.json
```

JSON: `results/2026-12-25_ds/da17/recount_power_9b.json`.
