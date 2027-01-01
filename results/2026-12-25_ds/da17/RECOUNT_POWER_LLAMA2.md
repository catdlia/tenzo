# Незалежний перерахунок потужності проби D-A17, пара Llama-2

01.01.2027, гілка `agent2/2026-12-25-ds`. Відповідь на лист core `ds_core_68.txt` (01.01 08:45).
Дані: `~/tenzo-refs/bits-raw/_modal_da17c/da17c_00ad1fe7/llama2/dev/llama-2-7b/{fp,u16,u8}/{pol,deu}/outputs.jsonl`.

## Що бачив наперед

До власних чисел відкривав лише `manifest.sha256` (`sha256sum -c` — усі 17 файлів OK)
і список/розміри файлів. `power_llama2.json`, `logs/`, `pair_meta.json`, `core_cloud_123`,
`da17_probe/` і нові записи PLAN від 01.01 не відкривав, доки власний
`recount_power_llama2.json` не був записаний.

## Код і метод

- Власний код: `results/2026-12-25_ds/da17/recount_power_llama2.py` (копія методу 9B,
  не імпортує `scripts/bits_da17.py`).
- Підпис міри: `chrF++ (sacrebleu 2.6.0, word_order=2, beta=2)`; `--selftest`:
  76.154461 vs 76.154461.
- Потужність: парний бутстреп за правилом §21 / §23, власне зерно `20261231`,
  окремо для u16/u8, `b_outer = b_inner = 1000`, цільовий n = 1012, поріг 0.8;
  CPU, `MemoryMax=2G`, один процес.

## Точки й chrF++ fp

| Схема | Мова | chrF++ fp (моє) | chrF++ fp (core) | Втрата chrF++ (моє = core) |
|---|---|---:|---:|---:|
| u16 | pol | 40.4776930330 | 40.48 | 0.01242483261297167 |
| u16 | deu | 53.6834909238 | 53.68 | 0.002954663106400801 |
| u8 | pol | 40.4776930330 | 40.48 | 0.44676698706354756 |
| u8 | deu | 53.6834909238 | 53.68 | 0.7325493084224348 |

Точкові втрати й пер-реченнєвий розкид збіглися з core до цифр; `chrF++ fp`
збігається з `pair_meta.json` і `da17_probe/probe_loss.csv` (округлення до 2 знаків).

Описові 95 % інтервали втрати (парний бутстреп, 2000, моє зерно):
- u16: pol [−0.3547, 0.3324], deu [−0.3014, 0.3130];
- u8: pol [−0.0301, 0.9301], deu [0.2847, 1.1767].
(У core інше зерно, межі трохи інші; на потужність не впливає.)

## Потужність: моє проти core

| Схема | Моя потужність (1000×1000) | core `power_llama2.json` (400×400) | Моє per-lang (pol/deu) | core per-lang (pol/deu) |
|---|---:|---:|---:|---:|
| u16 | 0.0000 (0/1000) | 0.0000 (0/400) | 0.032 / 0.031 | 0.035 / 0.0425 |
| u8 | 0.0330 (33/1000) | 0.0350 (14/400) | 0.124 / 0.272 | 0.1275 / 0.265 |

Розбіжності в межах шуму бутстрепу (400 vs 1000 зовнішніх наборів, різні зерна).
Висновок однаковий: **потужності немає** (0.000–0.035 проти порога 0.8), тож
вердикт проти порога не розходиться.

`N_needed` (моє, 3.21): u16 pol 12 617 827, deu 173 345 990, joint 173 345 990;
u8 pol 17 685, deu 5 989, joint 17 685.

## Відтворення

```bash
PYTHONPATH=/tmp/opencode/pylibs python results/2026-12-25_ds/da17/recount_power_llama2.py --selftest
PYTHONPATH=/tmp/opencode/pylibs systemd-run --user --scope -q -p MemoryMax=2G \
  python results/2026-12-25_ds/da17/recount_power_llama2.py \
    --data-root /home/illia/tenzo-refs/bits-raw/_modal_da17c/da17c_00ad1fe7/llama2 \
    --flores /tmp/opencode/da17_7b_recount/flores/flores200_dataset \
    --seed 20261231 --out results/2026-12-25_ds/da17/recount_power_llama2.json
```

JSON: `results/2026-12-25_ds/da17/recount_power_llama2.json`.
