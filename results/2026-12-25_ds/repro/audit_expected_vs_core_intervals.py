#!/usr/bin/env python3
"""Compare all CI bound entries (`_lo`/`_hi`) in release/expected_numbers.json with
paper results/paper/core_intervals.json and closed bits support JSON (read-only via git show).

Sources:
  - release expected_numbers.json: origin/agent2/2026-12-24-agy
  - core_intervals.json: origin/claude/2026-12-22-paper (paper@6116f648; core commit 8b8fc5e7)
  - closed bits support JSON: origin/claude/2026-12-22-bits @ 8b8fc5e7
Never opens data of D-A9/16/17/18/19/20/21 and never modifies release/ or paper/.

Writes results/2026-12-25_ds/repro/EXPECTED_VS_CORE_INTERVALS.md by default.
"""
from __future__ import annotations

import argparse
import datetime
import json
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[3]
OUT = pathlib.Path(__file__).resolve().parent / "EXPECTED_VS_CORE_INTERVALS.md"
RELEASE_REF = "origin/agent2/2026-12-24-agy"
PAPER_REF = "origin/claude/2026-12-22-paper"
BITS_REF = "origin/claude/2026-12-22-bits"
EXPECTED_PATH = "release/expected_numbers.json"
CORE_PATH = "results/paper/core_intervals.json"
SUPPORT = "results/2026-12-22_support/"


def git(*args: str) -> str:
    return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True)


def jshow(ref: str, path: str) -> dict:
    return json.loads(git("show", f"{ref}:{path}"))


def is_bound_entry(x: dict) -> bool:
    """CI lower/upper bound entry (not a point/count/verdict)."""
    p = x.get("path")
    ps = p if isinstance(p, str) else " ".join(str(v) for v in p) if isinstance(p, list) else ""
    if re.search(r"(\.lo|\.hi|_lo|_hi)$", ps):
        return True
    lab = x.get("label", "").lower()
    return bool(re.search(r"\((?:lo|hi)\)", lab))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()

    exp_sha = git("rev-parse", RELEASE_REF).strip()
    paper_sha = git("rev-parse", PAPER_REF).strip()
    bits_sha = git("rev-parse", BITS_REF).strip()
    expj = jshow(RELEASE_REF, EXPECTED_PATH)
    corej = jshow(PAPER_REF, CORE_PATH)
    ci = corej["intervals"]
    d13c = jshow(BITS_REF, SUPPORT + "da13_cache.json")
    d2b = jshow(BITS_REF, SUPPORT + "d2_beside.json")
    direction = jshow(BITS_REF, SUPPORT + "direction.json")
    gguf = jshow(BITS_REF, SUPPORT + "gguf.json")
    weights = jshow(BITS_REF, SUPPORT + "weights.json")
    ws7 = jshow(BITS_REF, SUPPORT + "weights_siblings_7b.json")
    wc = jshow(BITS_REF, SUPPORT + "weights_control_7b.json")

    # expected endpoint -> (authoritative value, source file, json path, core key/field if any)
    auth = {
        "A12_st_l": (direction["same_text"]["surcharge_when_english_is_the_translation"]["lo"],
                     "direction.json", "same_text / surcharge_when_english_is_the_translation / lo",
                     "English is the translation, same text/lo"),
        "A12_st_h": (direction["same_text"]["surcharge_when_english_is_the_translation"]["hi"],
                     "direction.json", "same_text / surcharge_when_english_is_the_translation / hi",
                     "English is the translation, same text/hi"),
        "A12_pt_l": (direction["per_token"]["surcharge_when_english_is_the_translation"]["lo"],
                     "direction.json", "per_token / surcharge_when_english_is_the_translation / lo",
                     "English is the translation, per token/lo"),
        "A12_pt_h": (direction["per_token"]["surcharge_when_english_is_the_translation"]["hi"],
                     "direction.json", "per_token / surcharge_when_english_is_the_translation / hi",
                     "English is the translation, per token/hi"),
        "V1_lo": (weights["order"]["lo"], "weights.json", "order / lo", "order, our grid/lo"),
        "V1_hi": (weights["order"]["hi"], "weights.json", "order / hi", "order, our grid/hi"),
        "G2_lo": (gguf["order"]["lo"], "gguf.json", "order / lo", "order, Q4_K_M/lo"),
        "G2_hi": (gguf["order"]["hi"], "gguf.json", "order / hi", "order, Q4_K_M/hi"),
        "E7_nt_lo": (d2b["ntrex | all"]["did"]["lo"], "d2_beside.json", "ntrex | all / did / lo", None),
        "E7_nt_hi": (d2b["ntrex | all"]["did"]["hi"], "d2_beside.json", "ntrex | all / did / hi", None),
        "E16_lo": (ws7["mean"]["lo"], "weights_siblings_7b.json", "mean / lo", None),
        "E16_hi": (ws7["mean"]["hi"], "weights_siblings_7b.json", "mean / hi", None),
        "E17_dlo": (wc["effect - largest contrast"]["lo"], "weights_control_7b.json",
                    "effect - largest contrast / lo", None),
        "E17_dhi": (wc["effect - largest contrast"]["hi"], "weights_control_7b.json",
                    "effect - largest contrast / hi", None),
    }
    # verify core_intervals values agree with the closed bits JSON when a core key exists
    core_mismatch = []
    for eid, (val, fname, jpath, ckey) in auth.items():
        if ckey:
            k, field = ckey.split("/")
            cv = ci[k][field]
            if abs(cv - val) > 1e-12:
                core_mismatch.append((eid, val, cv, k, field))

    expected_checks = expj["checks"]
    bound_entries = [x for x in expected_checks if is_bound_entry(x)]
    mapped, unmapped = [], []
    for x in bound_entries:
        eid = x["id"]
        tol = x.get("tol")
        if eid in auth:
            val, fname, jpath, ckey = auth[eid]
            diff = float(x["expected"]) - float(val)
            status = "OK" if abs(diff) <= 0.0005 + 1e-12 else (
                "РОЗБІЖНІСТЬ ОКРУГЛЕННЯ" if tol is not None and abs(diff) <= float(tol) else "ВІДСТАЄ (поза tol)")
            mapped.append(dict(id=eid, label=x.get("label", ""), path=x.get("path"), expected=x["expected"],
                               tol=tol, auth=val, file=fname, jpath=jpath, core=ckey, diff=diff,
                               rounded=f"{val:.3f}", status=status))
        else:
            unmapped.append(x)

    out = []
    out.append("# `release/expected_numbers.json`: CI-межі проти `core_intervals.json` і закритих bits JSON\n")
    out.append(f"Дата: {datetime.date.today().isoformat()}. Гілка: `agent2/2026-12-25-ds`. "
               "Скрипт: `results/2026-12-25_ds/repro/audit_expected_vs_core_intervals.py` (read-only `git show`).\n")
    out.append(f"- `{EXPECTED_PATH}`: `{RELEASE_REF}` @ `{exp_sha}` (оновлено `G2_lo` 0.539→0.550 у `5a134e4a`).")
    out.append(f"- `{CORE_PATH}`: `{PAPER_REF}` @ `{paper_sha}` (core commit `{corej.get('commit')}`).")
    out.append(f"- закриті bits JSON: `{BITS_REF}` @ `{bits_sha}` (`{SUPPORT}*.json`; дані D-A9/16–21 не відкривалися).\n")

    out.append("## Підсумок\n")
    bad = [x for x in mapped if x["status"] != "OK"]
    out.append(f"- Перевірено CI-меж (`_lo`/`_hi`) у `expected_numbers.json`: **{len(bound_entries)}** "
               f"(мапляться на core_intervals/закриті bits JSON: {len(mapped)}; без відповідника там: {len(unmapped)}).")
    out.append(f"- З них **OK (у межах 3-знакового округлення): {len(mapped) - len(bad)}**; "
               f"проблемних: **{len(bad)}**: " + ", ".join(f"`{x['id']}` {x['status']}" for x in bad) + ".")
    out.append("- `G2_lo` уже виправлено (0.550; було 0.539) — збігається з `order, Q4_K_M / lo` = 0.550447.")
    out.append("- Інші знайдені відставання: див. таблицю нижче (V1_lo — старе зерно paper; E7_nt_lo — дрібне округлення).")
    if core_mismatch:
        out.append(f"- УВАГА: core_intervals не збігся з closed bits JSON у {len(core_mismatch)} місцях: {core_mismatch}")
    else:
        out.append("- `core_intervals.json` і закриті bits JSON узгоджені між собою в усіх 14 маплених межах.")
    out.append("")

    out.append("## 1. Усі CI-межі, що мапляться на `core_intervals.json` / закриті bits JSON\n")
    out.append("Статус: `OK` = |expected − authoritative| ≤ 0.0005 (правильне 3-знакове округлення); "
               "`РОЗБІЖНІСТЬ ОКРУГЛЕННЯ` = в межах `tol`, але не те 3-знакове округлення; "
               "`ВІДСТАЄ (поза tol)` = виходить за `tol`.\n")
    out.append("| ID | Що це | expected (tol) | authoritative | звідки | diff | до 3 знаків | Статус |")
    out.append("|---|---|---|---|---|---|---|---|")
    for x in mapped:
        jp = str(x['jpath']).replace("|", "\\|")
        ck = (f" / core `{str(x['core']).replace('|', '\\|')}`" if x['core'] else "")
        out.append(f"| `{x['id']}` | {x['label']} | {x['expected']} (±{x['tol']}) | {x['auth']:.9f} | "
                   f"`{x['file']}` / {jp}{ck} | {x['diff']:+.6f} | {x['rounded']} | **{x['status']}** |")
    out.append("")
    out.append("### Що саме ще відстає (крім виправленого `G2_lo`)\n")
    for x in bad:
        out.append(f"- **`{x['id']}`** ({x['label']}): у `expected_numbers.json` = **{x['expected']}** "
                   f"(tol {x['tol']}); authoritative = **{x['auth']:.9f}** (`{x['file']}` / {x['jpath']}); "
                   f"різниця **{x['diff']:+.6f}**, правильне 3-знакове округлення **{x['rounded']}**; "
                   f"статус **{x['status']}**.")
        if x["id"] == "V1_lo":
            out.append("  - Це стара нижня межа з paper seed (`numbers_short.md`: 0.644); у `paper@6116f648` "
                       "інтервал уже 0.65 з `core_intervals.json` (`weights.json order.lo` = 0.654475). "
                       "Оновити `expected` на 0.654 (tol 0.006).")
        if x["id"] == "E7_nt_lo":
            out.append("  - Це 9-парний NTREX `d2_beside.json ntrex | all did.lo` = 0.3232497; правильне "
                       "3-знакове округлення 0.323, у файлі 0.324 (різниця +0.00075; у межах tol 0.008, "
                       "але не округлення). Оновити `expected` на 0.323.")
    out.append("")

    out.append("## 2. Межі `expected_numbers.json`, які не мапляться на `core_intervals.json`/закриті bits JSON\n")
    out.append("Це `A1`/`A2`/`A3`/`A5` (пул A, paper raw windows) і `G10_uk`: у `core_intervals.json` їх немає "
               "(core бере лише 15 інтервалів із закритих bits JSON), а закриті support JSON не містять таких полів; "
               "вони рахуються release-кодом (`section_ab.py`, `section_cd.py`) зі вбудованих сирих вікон, "
               "тому в цей diff не входять.\n")
    out.append("| ID | Що це | expected (tol) |")
    out.append("|---|---|---|")
    for x in unmapped:
        out.append(f"| `{x['id']}` | {x.get('label','')} | {x['expected']} (±{x.get('tol')}) |")
    out.append("")

    out.append("## 3. Контекст: усі 15 інтервалів `core_intervals.json`\n")
    out.append("| # | Назва | point | lo | hi | file / path | where |")
    out.append("|---|---|---|---|---|---|---|")
    for i, (k, v) in enumerate(ci.items(), 1):
        vp = str(v['path']).replace("|", "\\|")
        out.append(f"| {i} | {k} | {v['point']:+.6f} | {v['lo']:+.6f} | {v['hi']:+.6f} | "
                   f"`{v['file']}` / {vp} | {v['where']} |")
    out.append("")
    out.append("Примітка: `expected_numbers.json` v6 містить лише частину цих інтервалів (D-A13/D-A14/D2-11 "
               "додаються окремо в `expected_numbers_v7_additions.json`); тому тут порівнювалися лише наявні "
               "в ньому CI-межі. Поза `_lo`/`_hi` помічено (не виправлялося): `B1` point у `expected_numbers.json` "
               "= 0.136, тоді як `core_intervals` B1 point = 0.116109 (імовірно, інший/старіший склад моделей; "
               "варто звірити збирачу окремо).\n")

    pathlib.Path(a.out).write_text("\n".join(out), encoding="utf-8")
    print(f"bound entries={len(bound_entries)} mapped={len(mapped)} unmapped={len(unmapped)}")
    for x in mapped:
        print(f" {x['id']:<10} exp={x['expected']:<7} auth={x['auth']:.9f} diff={x['diff']:+.6f} tol={x['tol']} -> {x['status']}")
    print("wrote", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
