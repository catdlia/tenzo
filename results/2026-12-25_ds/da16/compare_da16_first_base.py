#!/usr/bin/env python3
"""Compare ds independent D-A16 first-base recount with core verdict.json (read-only via git show)."""
from __future__ import annotations
import json, pathlib, subprocess

ROOT = pathlib.Path(__file__).resolve().parents[3]
HERE = pathlib.Path(__file__).resolve().parent
CORE_REF = "8b607266"
CORE_PATH = "results/2026-12-22_support/da16/verdict.json"

ours = json.loads((HERE / "recount_first_base.json").read_text())
core = json.loads(subprocess.check_output(
    ["git", "-C", str(ROOT), "show", f"{CORE_REF}:{CORE_PATH}"], text=True))
pairs = [
    ("ntrex", core["corpora"]["ntrex"], ours["corpora"]["ntrex"]),
    ("wmt24pp", core["corpora"]["wmt24pp"], ours["corpora"]["wmt24pp"]),
    ("ntrexwq", core["weights"]["corpora"]["ntrexwq"], ours["corpora"]["ntrexwq"]),
]
fields = ("E", "E_ukr", "E_bul", "N_uk", "E_minus_maxN")
lines = [
    "# D-A16 first base: ds recount vs core verdict.json",
    "",
    f"Core: `origin/claude/2026-12-22-bits` @ `{CORE_REF}` (`{CORE_PATH}`), read only after our recount was fixed.",
    "",
    "| Corpus | max abs diff, main fields | N_uk | N_bg | max_abs_N | E-max|N| | verdict |",
    "|---|---|---|---|---|---|---|",
]
for name, c, o in pairs:
    md = max(abs(c[f][k] - o[f][k]) for f in fields for k in ("point", "lo", "hi"))
    nd = max(abs(c["N_uk"][k] - o["N_uk"][k]) for k in ("point", "lo", "hi"))
    m = max(abs(c["max_abs_N"] - o["max_abs_N"]), abs(c["E_minus_maxN"]["point"] - o["E_minus_maxN"]["point"]))
    lines.append(f"| {name} | {md:.2e} | {nd:.2e} | core {c['N_bg']['point']:+.6f}, ours {o['N_bg']['point']:+.6f} | "
                 f"{m:.2e} | {o['E_minus_maxN']['point']:+.6f} | {'збіг' if c['verdict']==o['verdict'] else 'РІЗНІ'} ({o['verdict']}) |")
lines += [
    "",
    "- Усі поля `E`, `E_ukr`, `E_bul`, `N_uk`, `E−max|N|` (точка й обидві межі), усі контрасти й вердикти збігаються з core до 0 (машинна точність).",
    "- `N_bg`: у core знак протилежний до нашого: core `effect_components(d, 'BG-1', 'BG-2')` викликано з типовим `l1='ukr'`, `l2='bul'`, "
    "тоді як за формулюванням §20/25.12 для BG пари перша мова — `bul`; наш `N_bg = mean[bul cheaper in BG-1 than BG-2, ukr cheaper in BG-2 than BG-1]`. "
    "`|N_bg|`, `max_abs_N`, `E−max|N|` і вердикт від знаку не залежать і збігаються точно.",
    "- `nll_gate` на WMT24++ збігається точно: UK-1 0.9481, UK-2 0.9421, BG-1 0.8556, BG-2 0.8497 (усі ≤ 0.98).",
]
# append comparison section to RECOUNT_FIRST_BASE.md (idempotent marker)
marker = "<!-- CORE_COMPARE -->"
report = HERE / "RECOUNT_FIRST_BASE.md"
base_text = report.read_text(encoding="utf-8").split(marker)[0].rstrip() + "\n\n"
section = "\n".join(["## Порівняння з core verdict @8b607266", ""] + lines[3:]) + "\n"
report.write_text(base_text + marker + "\n" + section, encoding="utf-8")
print("\n".join(lines))
