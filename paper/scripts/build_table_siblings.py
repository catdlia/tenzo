#!/usr/bin/env python3
"""Table 1 of the eight-page paper from the committed results/paper/sibling_table.json (scripts/sibling_table.py) and siblings_q4km.json (scripts/recount_da12.py). No number is typed here.

    python3 paper/scripts/build_table_siblings.py           # write paper/latex/generated/tab_siblings.tex
    python3 paper/scripts/build_table_siblings.py --check   # exit 1 if the file differs
"""
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "paper/latex/generated/tab_siblings.tex"
rows = json.load(open(ROOT / "results/paper/sibling_table.json"))["rows"]
real = {r["base"]: r for r in json.load(open(ROOT / "results/paper/siblings_q4km.json"))["rows"]}
LANGS = ("DE", "CS", "PL", "BG", "UK", "TR", "EL")
NAMES = {"mamaylm-4b": "MamayLM", "bggpt-4b": "BgGPT", "mamaylm-9b": "MamayLM", "bggpt-9b": "BgGPT", "bielik-7b": "Bielik", "leolm-7b": "LeoLM", "qra-7b": "Qra", "leolm-llama2-7b": "LeoLM"}
WHERE = {("cache", "ntrex"): "cache, NTREX", ("cache", "wmt24pp"): "cache, WMT24++", ("weights", "ntrex"): "weights, NTREX", ("q4km", "ntrex"): r"\texttt{Q4\_K\_M}, NTREX"}
num = lambda v: f"${v:+.2f}$"
L = ["% written by paper/scripts/build_table_siblings.py from results/paper/sibling_table.json and siblings_q4km.json", r"\begin{tabular}{@{}llrrrrrrrrr@{}}", r"\toprule",
     "Base, siblings & What & " + " & ".join(LANGS) + r" & Effect & Placebo \\"]
assert len(rows) == 12 and len(real) == 3
rows = [(j, r) for i in range(0, 12, 3) for j, r in enumerate(rows[i:i + 3] + [real[b] for b in [rows[i]["base"]] if b in real])]
for i, r in rows:
    if i == 0:
        L.append(r"\midrule")
    first = (r["base"], f"{NAMES[r['first']]} ({r['taught'][0]})", f"{NAMES[r['second']]} ({r['taught'][1]})", "")[i]
    cells = []
    for l in LANGS:
        if l == r["taught"][0]:
            cells.append(r"$\mathbf{" + f"{r['effect_first'][0]:+.2f}" + "}$")
        elif l == r["taught"][1]:
            cells.append(r"$\mathbf{" + f"{-r['effect_second'][0]:+.2f}" + "}$")
        else:
            cells.append(num(r["not_taught"][l][0]) if l in r["not_taught"] else "")
    m = r["mean"]
    mark = r"\rlap{$^{\dagger}$}" if r["rule"].startswith("description") else ""
    L.append(" & ".join([first, WHERE[r["kind"], r["corpus"]], *cells, f"${m[0]:.2f}$ $[{m[1]:.2f}, {m[2]:.2f}]$" + mark, f"${r['placebo']:.2f}$" if r["placebo"] is not None else "--"]) + r" \\")
L += [r"\bottomrule", r"\end{tabular}"]
new = "\n".join(L) + "\n"
if "--check" in sys.argv:
    sys.exit(0 if OUT.exists() and OUT.read_text() == new else "tab_siblings.tex differs: run build_table_siblings.py")
OUT.write_text(new)
print(new)
