#!/usr/bin/env python3
"""Single CPU runner for all read-only repro/hygiene/filter audits.

Runs (in the repo root, PYTHONDONTWRITEBYTECODE=1, only read-only git show / origin refs):
  * verify_tables.py                 — README_TABLES paths + raw CSV repro (writes nothing)
  * audit_main_tex_numbers.py        — main_8.tex numbers vs closed JSON (updates MAIN_TEX_NUMBERS_DIFF.md)
  * audit_bib_integrity.py           — bib/cite integrity (updates BIB_INTEGRITY.md)
  * audit_expected_vs_core_intervals.py — expected/v7 additions vs core_intervals (updates EXPECTED_VS_CORE_INTERVALS.md)
  * scan_paper_release_hygiene.py    — source hygiene scan (updates PAPER_HYGIENE.md)
  * test_release_v7_pool_a.py        — Pool A v7 spec tests (stdout only)
  * test_v7_filters.py               — D2 WMT filter + ms_a11 5 vs 7 tests (stdout only)

Prints a summary table of exit codes and writes results/2026-12-25_ds/repro/AUDITS_SUMMARY.md.
Does not modify paper/, release/ or master; exit code 0 iff every audit exits 0.
"""
from __future__ import annotations

import datetime as _dt
import os
import pathlib
import subprocess
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = HERE / "AUDITS_SUMMARY.md"

AUDITS = [
    ("verify_tables.py", "README_TABLES paths/scripts/commands + raw CSV recomputations"),
    ("audit_main_tex_numbers.py", "main_8.tex numbers vs closed JSON / core_intervals"),
    ("audit_bib_integrity.py", "bib entries vs citations (origin paper branch)"),
    ("audit_expected_vs_core_intervals.py", "expected_numbers + v7 additions vs core_intervals"),
    ("scan_paper_release_hygiene.py", "paper/release source hygiene"),
    ("test_release_v7_pool_a.py", "v7 Pool A excludes / spec checks"),
    ("test_v7_filters.py", "D2 WMT 8-pair filter and ms_a11 5-vs-7 filter checks"),
]

RESULT_MARKERS = ("RESULT:", "checks:", "OK:", "critical=", "bound entries=", "ok")


def git_summary() -> tuple[str, str]:
    try:
        head = subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], text=True
        ).strip()
    except Exception:
        head = "unknown"
    try:
        branch = subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "--abbrev-ref", "HEAD"], text=True
        ).strip()
    except Exception:
        branch = "unknown"
    return branch, head


def extract_result(stdout: str, stderr: str, rc: int) -> str:
    lines = [ln.strip() for ln in stdout.splitlines() if ln.strip()]
    for ln in reversed(lines):
        if ln.startswith("RESULT:"):
            return ln
    # verify_tables prints a JSON object ending with "ok": true/false
    for ln in reversed(lines):
        if '"ok"' in ln:
            return ln.strip().strip("{},")
    # audit scripts print their short summary near the end
    picked = []
    for ln in lines[-12:]:
        if any(m in ln for m in ("checks:", "OK:", "critical=", "bound entries=", "unmapped=", "bib entries=", "additions ")):
            picked.append(ln)
    if picked:
        return " | ".join(picked[-4:])
    for ln in reversed(lines):
        if ln.startswith("wrote "):
            continue
        if lines:
            return ln[:200]
    if lines:
        return lines[-1][:200]
    if stderr.strip():
        return "stderr: " + stderr.strip().splitlines()[-1][:200]
    return f"exit {rc}" if rc else "ok"


def main() -> int:
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    rows = []
    for script, desc in AUDITS:
        path = HERE / script
        t0 = time.time()
        if not path.exists():
            rows.append(dict(script=script, desc=desc, rc=127, result="missing script", sec=0.0))
            continue
        proc = subprocess.run(
            [sys.executable, str(path)],
            cwd=str(ROOT),
            env=env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=900,
        )
        sec = time.time() - t0
        rows.append(dict(
            script=script,
            desc=desc,
            rc=proc.returncode,
            result=extract_result(proc.stdout, proc.stderr, proc.returncode),
            sec=sec,
        ))
        print(f"{script:<40} rc={proc.returncode:<2} {sec:6.1f}s  {rows[-1]['result']}", flush=True)

    all_ok = all(r["rc"] == 0 for r in rows)
    branch, head = git_summary()
    now = _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = [
        "# Зведення read-only repro / hygiene / filter аудитів",
        "",
        f"Оновлено: {now}. Гілка `{branch}` @ `{head}`. Запуск: `python3 results/2026-12-25_ds/repro/run_repro_audits.py`.",
        "",
        f"**Підсумок: {'PASS' if all_ok else 'FAIL'} ({sum(1 for r in rows if r['rc'] == 0)}/{len(rows)} аудитів exit 0).**",
        "",
        "| Аудит | Що перевіряє | exit | Результат | Час, с |",
        "|---|---|---|---|---|",
    ]
    for r in rows:
        res = r["result"].replace("|", "\\|")
        lines.append(f"| `{r['script']}` | {r['desc']} | **{r['rc']}** | {res} | {r['sec']:.1f} |")
    lines += [
        "",
        "## Примітки",
        "- Усі перевірки лише читають `origin/*` через `git show`/`git ls-tree`; `paper/`, `release/`, `master` і чужі гілки не змінюються.",
        "- `audit_main_tex_numbers.py`, `audit_bib_integrity.py`, `audit_expected_vs_core_intervals.py`, `scan_paper_release_hygiene.py` перезаписують свої звіти (`MAIN_TEX_NUMBERS_DIFF.md`, `BIB_INTEGRITY.md`, `EXPECTED_VS_CORE_INTERVALS.md`, `PAPER_HYGIENE.md`) у `results/2026-12-25_ds/repro/`.",
        "- `verify_tables.py`, `test_release_v7_pool_a.py`, `test_v7_filters.py` нічого не пишуть (лише stdout).",
        "- Відкриті дані `D-A9/16/17/18/19/20/21` не читаються; важкі процеси не потрібні (лише CPU, кілька секунд).",
    ]
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {OUT}")
    print(f"SUMMARY: {'PASS' if all_ok else 'FAIL'} ({sum(1 for r in rows if r['rc'] == 0)}/{len(rows)})")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
