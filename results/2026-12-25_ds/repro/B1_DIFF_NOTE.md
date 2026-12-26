# B1: `0.136` у `release/expected_numbers.json` проти `0.116109` у `core_intervals.json`

Дата: 26.12.2026. Гілка `agent2/2026-12-25-ds`. Перевірка read-only (`git show`), без редагування
`release/`, `paper/` чи `master`.

## Джерела

- `origin/agent2/2026-12-24-agy` @ `916f86c66f912bec529ba259c4a430a368e4add4`:
  `release/expected_numbers.json` → `B1` = `0.136` (tol `0.003`, label `Rule B1 UK (12 models)`),
  `B1_v` = `inconclusive`; `release/sources.json` → `commits.bits = 1370bd02f5245550c7411a8cc59a8348de142ffb`.
- `origin/claude/2026-12-22-bits` @ `1370bd02`: `results/2026-12-22_bits/verdicts.json` (12 моделей у пулі B1).
- `origin/claude/2026-12-22-bits` @ `8b8fc5e7`: `results/2026-12-22_bits/verdicts.json` (13 моделей у пулі B1).
- `origin/claude/2026-12-22-paper` @ `6116f648`: `results/paper/core_intervals.json` →
  `Ukrainian per token, rule B1` = `point 0.11610984525963644`, `lo -0.04174144103609344`, `hi 0.29235171753725864`
  (core commit `8b8fc5e7`).

## Що саме дає кожне число

### `0.136` — 12 моделей, закритий знімок `bits@1370bd02` (pin у `release/sources.json`)

`B1.ntrex.a` у `bits@1370bd02`:

| Поле | Значення |
|---|---|
| point | **0.13584142569982768** → `0.136` |
| lo / hi | -0.007554797718220836 / 0.30118615019969686 |
| t_lo / t_hi | -0.05662148633469896 / 0.3283043377343543 |
| families | 7 |
| share_positive | 0.6666666666666666 = **8/12** |
| `by_family.Qwen3` | -0.005007864311599608 |
| verdict | `невизначено` (`inconclusive`) |
| without_adapted.point | 0.13004172934991837 |

Склад пулу (12, `models[*].pool == true`):
`bggpt-9b`, `eurollm-1.7b`, `gemma-2-9b-it`, `gemma-3-12b-pt`, `gemma-3-4b-pt`, `llama-3.1-8b`,
`llama-3.2-3b`, `mamaylm-9b`, `olmo-2-1b`, `qwen3-1.7b`, `qwen3-14b`, `smollm3-3b`.
(`qwen2.5-0.5b`, `qwen2.5-1.5b` — `pool=false`.)

Отже, `expected_numbers.json` `B1=0.136` — **правильне 3-знакове округлення** `0.135841` для старого
12-модельного знімка, на який досі вказує `release/sources.json` (`bits=1370bd02`). Різниця з `0.136`:
`+0.000159` (у межах `tol 0.003`).

### `0.116109` — 13 моделей, поточний `bits@8b8fc5e7` і `core_intervals.json`

Коміт `744cfe79` («Qwen3-8B in B1, 13 of 14 models…») додав `qwen3-8b` у пул B1 (`family=Qwen3`,
`pool=true`, `gates_ok=true`). `B1.ntrex.a` у `bits@8b8fc5e7`:

| Поле | Значення |
|---|---|
| point | **0.11610984525963644** → `0.116` |
| lo / hi | -0.04174144103609344 / 0.29235171753725864 |
| t_lo / t_hi | -0.09583425646706109 / 0.32805394698633394 |
| families | 7 |
| share_positive | 0.6153846153846154 = **8/13** |
| `by_family.Qwen3` | -0.14312892739293837 |
| verdict | `невизначено` (`inconclusive`) |
| without_adapted.point | 0.11031014890972712 |

Склад пулу (13): ті самі 12 + **`qwen3-8b`**.

## Різниця `0.136` vs `0.1161`

| Величина | 12 моделей (`1370bd02`) | 13 моделей (`8b8fc5e7`) | Різниця |
|---|---|---|---|
| кількість моделей | 12 | 13 (+`qwen3-8b`) | +1 |
| point | 0.135841426 | 0.116109845 | **−0.019731580** |
| lo | −0.007554798 | −0.041741441 | −0.034186643 |
| hi | 0.301186150 | 0.292351718 | −0.008834432 |
| t_lo | −0.056621486 | −0.095834256 | −0.039212770 |
| t_hi | 0.328304338 | 0.328053947 | −0.000250391 |
| сімейство Qwen3, середнє | −0.005007864 | −0.143128927 | **−0.138121063** |
| частка моделей > 0 | 8/12 = 0.6667 | 8/13 = 0.6154 | −0.0513 |
| families | 7 | 7 | 0 |
| вердикт | невизначено | невизначено | без змін |

Причина зсуву точки: доданий `qwen3-8b` змінив середнє сімейства `Qwen3` на `−0.1381`, а через зважування
за 7 родинами (family mean) це знизило загальний point на `−0.01973` (`0.13584 → 0.11611`) і змінило
частку додатних моделей `8/12 → 8/13`. Вердикт в обох випадках `невизначено`, тому `B1_v=inconclusive`
не залежить від цієї різниці.

## Висновок і що робити збирачу

- `0.136` — **не помилка** для закритого 12-модельного знімка `bits@1370bd02` (на який посилається
  `release/sources.json`), але **відстає** від поточного `core_intervals.json` / `bits@8b8fc5e7`
  (13 моделей, `0.116109`), який використовує `paper@6116f648`.
- Щоб `release/expected_numbers.json` відповідав поточному paper/core, треба:
  1. підняти `release/sources.json` → `commits.bits` на `8b8fc5e7f5b5b575eb1af7d5581a5ad16befa03f`
     (або на узгоджений закритий commit із 13-модельним B1; `bits_da11`/інші pin перевірити окремо);
  2. у `release/expected_numbers.json` змінити `B1.expected` `0.136 → 0.116` (tol `0.003` лишити) і
     label `Rule B1 UK (12 models)` → `Rule B1 UK (13 models)`;
  3. `B1_v = inconclusive` лишити без змін;
  4. після зміни pin перевірити решту `expected_numbers.json` через `release/pkg_src/reproduce.py`
     (частина інших чисел теж може залежати від pin 1370bd02).
- Якщо ж release свідомо лишається на 12-модельному знімку `1370bd02`, тоді `B1=0.136` узгоджене з
  власним pin, але треба явно зафіксувати цю відмінність від `core_intervals.json` у `BRIEF.md`/README
  пакета, щоб не виглядало розбіжністю зі статтею.
