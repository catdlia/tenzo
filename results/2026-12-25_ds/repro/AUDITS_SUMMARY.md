# Зведення read-only repro / hygiene / filter аудитів

Оновлено: 2026-12-26 08:07 UTC. Гілка `agent2/2026-12-25-ds` @ `c5fb0d83`. Запуск: `python3 results/2026-12-25_ds/repro/run_repro_audits.py`.

**Підсумок: PASS (7/7 аудитів exit 0).**

| Аудит | Що перевіряє | exit | Результат | Час, с |
|---|---|---|---|---|
| `verify_tables.py` | README_TABLES paths/scripts/commands + raw CSV recomputations | **0** | "ok": true | 4.0 |
| `audit_main_tex_numbers.py` | main_8.tex numbers vs closed JSON / core_intervals | **0** | checks: {'OK': 45} total 45 | 0.1 |
| `audit_bib_integrity.py` | bib entries vs citations (origin paper branch) | **0** | bib entries=106 duplicates=0 cite_keys=44 missing=0 unused=62 year_bad=0 url_bad=0 doi_bad=0 email=0 abs_paths=0 rel_path_lines=13 non_anon_authors=0 \| critical=0 warnings=1 | 0.1 |
| `audit_expected_vs_core_intervals.py` | expected_numbers + v7 additions vs core_intervals | **0** | additions 94: 94/94 OK; core overlap 6/6 OK | 0.1 |
| `scan_paper_release_hygiene.py` | paper/release source hygiene | **0** | critical=0 warnings=3 | 0.1 |
| `test_release_v7_pool_a.py` | v7 Pool A excludes / spec checks | **0** | RESULT: PASS (26/26 checks) | 0.5 |
| `test_v7_filters.py` | D2 WMT 8-pair filter and ms_a11 5-vs-7 filter checks | **0** | RESULT: PASS (13/13 checks) | 0.1 |

## Примітки
- Усі перевірки лише читають `origin/*` через `git show`/`git ls-tree`; `paper/`, `release/`, `master` і чужі гілки не змінюються.
- `audit_main_tex_numbers.py`, `audit_bib_integrity.py`, `audit_expected_vs_core_intervals.py`, `scan_paper_release_hygiene.py` перезаписують свої звіти (`MAIN_TEX_NUMBERS_DIFF.md`, `BIB_INTEGRITY.md`, `EXPECTED_VS_CORE_INTERVALS.md`, `PAPER_HYGIENE.md`) у `results/2026-12-25_ds/repro/`.
- `verify_tables.py`, `test_release_v7_pool_a.py`, `test_v7_filters.py` нічого не пишуть (лише stdout).
- Відкриті дані `D-A9/16/17/18/19/20/21` не читаються; важкі процеси не потрібні (лише CPU, кілька секунд).
