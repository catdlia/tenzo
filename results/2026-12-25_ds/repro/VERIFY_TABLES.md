# Автоматична перевірка README_TABLES (26.12.2026)

Команда: `python3 results/2026-12-25_ds/repro/verify_tables.py` — вихід **0** (усі перевірки пройдено).

- шляхів/скриптів перевірено: **27**, відсутніх: **0**;
- команд із README перевірено: **13**, усі скрипти існують і компілюються;
- `release/expected_numbers.json` на `origin/agent2/2026-12-24-agy`: розібрано, **271** перевірок;
- числових перевірок із сирих CSV: **25**, збіглося **25**, розбіжностей **0**.

## Що саме звірено з сирими CSV

- D-A12 Q4_K_M 4b: отримано `0.1745313506463875`, очікувано `0.17` (допуск 0.006) — **OK**
- D-A12 Q4_K_M 9b: отримано `0.41353528977937337`, очікувано `0.41` (допуск 0.006) — **OK**
- D-A12 Q4_K_M 7b: отримано `0.8463809376856892`, очікувано `0.85` (допуск 0.006) — **OK**
- D-A13 Llama-2 NTREX mean: отримано `0.352104`, очікувано `0.352` (допуск 0.002) — **OK**
- D-A13 Llama-2 WMT24 mean: отримано `0.317481`, очікувано `0.317` (допуск 0.002) — **OK**
- D-A13 Llama-2 weights NTREX: отримано `0.300162`, очікувано `0.3` (допуск 0.002) — **OK**
- D-A14 M2 NTREX: отримано `0.875066`, очікувано `0.875` (допуск 0.002) — **OK**
- D-A14 M2 WMT24: отримано `0.760367`, очікувано `0.76` (допуск 0.002) — **OK**
- D-A14 M0 NTREX: отримано `-0.132692`, очікувано `-0.133` (допуск 0.002) — **OK**
- D-A14 M0 WMT24: отримано `-0.159426`, очікувано `-0.159` (допуск 0.002) — **OK**
- D2 9 pairs DiD: отримано `0.5539871947807717`, очікувано `0.554` (допуск 0.003) — **OK**
- D2 9 pairs DiD lo: отримано `0.32324966653272136`, очікувано `0.324` (допуск 0.008) — **OK**
- D2 9 pairs DiD hi: отримано `0.8055007103335741`, очікувано `0.806` (допуск 0.008) — **OK**
- D2 9 pairs fall: отримано `0.3239927088205095`, очікувано `0.324` (допуск 0.003) — **OK**
- D2 9 pairs count: отримано `9`, очікувано `9.0` (допуск 0) — **OK**
- D2 recount vs d2_eleven nine_pairs (full compare): отримано `0 diffs`, очікувано `0 diffs` (допуск 0) — **OK**
- siblings ('9b', 'cache', 'ntrex'): отримано `0.4960485033054176`, очікувано `0.496` (допуск 0.005) — **OK**
- siblings ('9b', 'cache', 'wmt24pp'): отримано `0.4896289412391952`, очікувано `0.49` (допуск 0.005) — **OK**
- siblings ('4b', 'cache', 'ntrex'): отримано `0.24537611132109016`, очікувано `0.245` (допуск 0.005) — **OK**
- siblings ('4b', 'cache', 'wmt24pp'): отримано `0.24021323097464253`, очікувано `0.24` (допуск 0.005) — **OK**
- siblings ('7b', 'cache', 'ntrex'): отримано `1.0077581952529981`, очікувано `1.008` (допуск 0.005) — **OK**
- siblings ('7b', 'cache', 'wmt24pp'): отримано `0.9197930008221094`, очікувано `0.92` (допуск 0.005) — **OK**
- siblings ('9b', 'weights', 'ntrex'): отримано `0.42680857617390955`, очікувано `0.427` (допуск 0.005) — **OK**
- siblings ('4b', 'weights', 'ntrex'): отримано `0.2140812859753074`, очікувано `0.214` (допуск 0.005) — **OK**
- siblings ('7b', 'weights', 'ntrex'): отримано `0.8430444357266185`, очікувано `0.843` (допуск 0.005) — **OK**

## Покриття expected_numbers.json

`release/expected_numbers.json` містить 271 ID. Повний `release/pkg_src/reproduce.py` не можна запустити з гілки
`origin/agent2/2026-12-24-agy`: у ній 17 файлів `release/`, а теки `release/pkg_src/data/` немає (дані не закомічені).
Тому скрипт звіряє з `expected_numbers.json` ті ID, які відтворюються з наявних у нас сирих CSV: D2 9 пар
(E7_nt, E7_nt_lo, E7_nt_hi, E7_nt_dr, E7_nt_n) і 9 точкових sibling-значень cache/weights
(E1, E2, E3_nt, E3_wm, E13_nt, E13_wm, E10, E11, E16), а також власні raw-перерахунки D-A12/D-A13/D-A14
і повне порівняння D2 з `d2_eleven.json` (0 розбіжностей). Решта ID потребує даних release-пакета, яких немає в git.

## Перевірені шляхи

- `paper/latex/generated/tab_siblings.tex` — origin/claude/2026-12-22-paper
- `paper/scripts/build_table_siblings.py` — origin/claude/2026-12-22-paper
- `release/expected_numbers.json` — origin/agent2/2026-12-24-agy
- `release/pkg_src` — origin/agent2/2026-12-24-agy
- `release/pkg_src/README.md` — origin/agent2/2026-12-24-agy
- `release/pkg_src/reproduce.py` — origin/agent2/2026-12-24-agy
- `release/sources.json` — origin/agent2/2026-12-24-agy
- `results/2026-12-22_req/core_da13/bits/` — origin/claude/2026-12-19-colab
- `results/2026-12-22_req/core_da13/wq/` — origin/claude/2026-12-19-colab
- `results/2026-12-22_req/core_da14/bits/` — origin/claude/2026-12-19-colab
- `results/2026-12-22_support/gguf` — local
- `results/2026-12-22_support/wq_da13` — origin/claude/2026-12-22-bits
- `results/2026-12-22_support/wq_siblings` — local
- `results/2026-12-22_support/wq_siblings/` — local
- `results/2026-12-25_ds/da12/recount_da12.py` — local
- `results/2026-12-25_ds/da13/recount_da13.py` — local
- `results/2026-12-25_ds/da14/recount.py` — local
- `results/2026-12-25_ds/figs/plot_da12.py` — local
- `results/2026-12-25_ds/figs/plot_da13.py` — local
- `results/2026-12-25_ds/figs/plot_da14.py` — local
- `results/paper/sibling_table.json` — origin/claude/2026-12-22-paper
- `results/paper/siblings_q4km.json` — origin/claude/2026-12-22-paper
- `scripts/bits_da13.py` — local
- `scripts/bits_da14.py` — local
- `scripts/bits_gguf.py` — local
- `scripts/bits_support.py` — local
- `scripts/bits_weights.py` — local

## Перевірені команди

- `python3 scripts/bits_support.py` — OK
- `python3 scripts/bits_weights.py siblings results/2026-12-22_support/wq_siblings 9b` — OK
- `python3 scripts/bits_weights.py siblings cache` — OK
- `python3 scripts/bits_gguf.py results/2026-12-22_support/gguf cuda   # формати llama.cpp (D-A7)` — OK
- `python3 scripts/bits_da13.py cache` — OK
- `python3 scripts/bits_da13.py weights results/2026-12-22_support/wq_da13` — OK
- `python3 scripts/bits_da14.py` — OK
- `python3 results/2026-12-25_ds/da12/recount_da12.py` — OK
- `python3 results/2026-12-25_ds/da13/recount_da13.py > /tmp/da13.json` — OK
- `python3 results/2026-12-25_ds/da14/recount.py > /tmp/da14.json` — OK
- `python3 results/2026-12-25_ds/figs/plot_da12.py` — OK
- `python3 results/2026-12-25_ds/figs/plot_da13.py` — OK
- `python3 results/2026-12-25_ds/figs/plot_da14.py` — OK
