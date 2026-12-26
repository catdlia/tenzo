#!/usr/bin/env python3
"""Run all autonomous synthetic selftests in one place (CPU only, outputs only under /tmp).

Runs:
  da16/recount_da16.py selftest
  da17/recount_da17.py selftest
  da18_da19/recount_da18_da19.py selftest
  da20/recount_da20.py selftest
  da21/recount_da21.py selftest
  da20/test_kaggle_da20.py
  da20/verify_da20_gates.py selftest
  da9/verify_da9_gates.py selftest
  figs/plot_da17_template.py --selftest
  figs/plot_da20_template.py --selftest
  figs/plot_da21_template.py --selftest

Usage: python3 results/2026-12-25_ds/recount_all_selftests.py [--log PATH]
Exit code 0 iff every selftest exits 0 and reports PASS.
"""
from __future__ import annotations

import argparse
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import time

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
D = "results/2026-12-25_ds"
TESTS = [
    ("recount_da16", [sys.executable, f"{D}/da16/recount_da16.py", "selftest"], True),
    ("recount_da17", [sys.executable, f"{D}/da17/recount_da17.py", "selftest"], True),
    ("recount_da18_da19", [sys.executable, f"{D}/da18_da19/recount_da18_da19.py", "selftest"], True),
    ("recount_da20", [sys.executable, f"{D}/da20/recount_da20.py", "selftest"], True),
    ("recount_da21", [sys.executable, f"{D}/da21/recount_da21.py", "selftest"], True),
    ("test_kaggle_da20", [sys.executable, f"{D}/da20/test_kaggle_da20.py"], True),
    ("verify_da20_gates", [sys.executable, f"{D}/da20/verify_da20_gates.py", "selftest"], True),
    ("verify_da9_gates", [sys.executable, f"{D}/da9/verify_da9_gates.py", "selftest"], True),
    ("verify_da16_gates", [sys.executable, f"{D}/da16/verify_da16_gates.py", "selftest"], True),
    ("verify_da17_gates", [sys.executable, f"{D}/da17/verify_da17_gates.py", "selftest"], True),
    ("verify_da18_da19_gates", [sys.executable, f"{D}/da18_da19/verify_da18_da19_gates.py", "selftest"], True),
    ("verify_da21_gates", [sys.executable, f"{D}/da21/verify_da21_gates.py", "selftest"], True),
    ("plot_da17_template", [sys.executable, f"{D}/figs/plot_da17_template.py", "--selftest"], False),
    ("plot_da20_template", [sys.executable, f"{D}/figs/plot_da20_template.py", "--selftest"], False),
    ("plot_da21_template", [sys.executable, f"{D}/figs/plot_da21_template.py", "--selftest"], False),
]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--log", help="write a short markdown log here")
    a = ap.parse_args()

    tmp = pathlib.Path(tempfile.mkdtemp(prefix="tenzo_selftests_", dir="/tmp/opencode"))
    env = dict(os.environ)
    env["TMPDIR"] = str(tmp)
    env["PYTHONDONTWRITEBYTECODE"] = "1"

    rows = []
    failed = 0
    for name, cmd, expects_pass in TESTS:
        t0 = time.time()
        try:
            p = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=600)
            rc, out, err = p.returncode, p.stdout, p.stderr
        except subprocess.TimeoutExpired as e:
            rc, out, err = 124, (e.stdout or ""), f"TIMEOUT after 600s\n{e.stderr or ''}"
        secs = time.time() - t0
        text = (out or "") + ("\n" + err if err else "")
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        result_line = next((ln for ln in reversed(lines)
                            if "RESULT:" in ln or ln == "wrote" or ln.startswith("wrote ")), "")
        if not result_line:
            result_line = lines[-1] if lines else "(no output)"
        # keep only the summary/result lines for the log
        summary_lines = [ln for ln in lines if "RESULT:" in ln or ln.startswith("wrote ")]
        ok = rc == 0 and "FAIL" not in text and (not expects_pass or "PASS" in result_line)
        if not ok:
            failed += 1
        rows.append(dict(name=name, cmd=" ".join(cmd[1:]), rc=rc, secs=secs, result=result_line,
                         ok=ok, summary=summary_lines, tail=lines[-8:]))

    w = max(len("selftest"), max(len(r["name"]) for r in rows))
    print(f"{'#':>2} | {'selftest':<{w}} | exit | {'result':<46} | ok")
    print("-" * (2 + 3 + w + 3 + 4 + 3 + 46 + 3 + 3))
    for i, r in enumerate(rows, 1):
        print(f"{i:>2} | {r['name']:<{w}} | {r['rc']:>4} | {r['result'][:46]:<46} | {'OK' if r['ok'] else 'FAIL'}")
    print(f"\nTOTAL: {len(rows) - failed}/{len(rows)} PASS" + ("" if not failed else f", {failed} FAILED"))
    if failed:
        for r in rows:
            if not r["ok"]:
                print(f"\n--- {r['name']} FAILED (exit {r['rc']}) ---")
                for ln in r["tail"]:
                    print(ln)
    shutil.rmtree(tmp, ignore_errors=True)

    if a.log:
        out = []
        out.append("# Зведений запуск усіх синтетичних selftest-ів\n")
        out.append("Скрипт: `results/2026-12-25_ds/recount_all_selftests.py` (CPU, `TMPDIR` — свіжий каталог у `/tmp/opencode`, `PYTHONDONTWRITEBYTECODE=1`; реальні дані D-A9/16/17/18/19/20/21 не відкриваються).\n")
        out.append("Команда запуску:\n```\nsystemd-run --user --scope -q -p MemoryMax=4G python3 results/2026-12-25_ds/recount_all_selftests.py --log results/2026-12-25_ds/SELFTEST_ALL.md\n```\n")
        out.append(f"Підсумок: **{len(rows) - failed}/{len(rows)} PASS**.\n")
        out.append("| # | selftest | команда | exit | результат | час, с | статус |")
        out.append("|---|---|---|---|---|---|---|")
        for i, r in enumerate(rows, 1):
            out.append(f"| {i} | `{r['name']}` | `{r['cmd']}` | {r['rc']} | `{r['result']}` | {r['secs']:.2f} | **{'OK' if r['ok'] else 'FAIL'}** |")
        out.append("")
        out.append("Результати (рядки `RESULT`/`wrote`):\n")
        for r in rows:
            out.append(f"- **{r['name']}**: " + ("; ".join(f"`{x}`" for x in r["summary"]) if r["summary"] else f"`{r['result']}`"))
        out.append("")
        out.append("Синтетичні PNG/PDF шаблонів створюються в `/tmp/opencode/tenzo_da*_plot_*`; у репозиторій не комітяться. "
                   "`TMPDIR` тимчасового запуску видаляється після завершення.")
        pathlib.Path(a.log).write_text("\n".join(out) + "\n", encoding="utf-8")
        print("wrote", a.log)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
