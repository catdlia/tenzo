#!/usr/bin/env python3
"""Table 1 of the four-page paper from the committed output results/paper/recount_gguf.txt. No number is typed here.

    python3 paper/scripts/build_table_text_cost.py           # write paper/latex/generated/tab_text_cost.tex
    python3 paper/scripts/build_table_text_cost.py --check   # exit 1 if the file differs
"""
import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
SRC, OUT = ROOT / "results/paper/recount_gguf.txt", ROOT / "paper/latex/generated/tab_text_cost.tex"
NAMES = {"falcon3-3b": "Falcon3-3B", "gemma-2-2b": "Gemma-2-2B-IT", "granite-3.3-2b": "Granite-3.3-2B", "phi-4-mini": "Phi-4-mini",
         "salamandra-2b": "Salamandra-2B", "tinyllama-1.1b": "TinyLlama-1.1B"}
COLS = ("tokens", "cache, 16 levels", "weights, 16 levels", "Q4_K_M")
text = SRC.read_text()
block = text[text.index("TABLE 1, same text"):text.index("margin of the rule")]
esc = [re.escape(c) for c in COLS]
rows = re.findall(r"^  (\S+)\s+" + r" \| ".join(c + r" x([\d.]+)" for c in esc) + r" \| r ([+-][\d.]+)$", block, re.M)
assert len(rows) == 6, len(rows)
total = [re.search(r"six models, " + c + r"\s+x([\d.]+) \[([\d.]+), ([\d.]+)\]", block).groups() for c in esc]
r = re.search(r"^Q4_K_M  mean r \+([\d.]+) \[\+([\d.]+), \+([\d.]+)\]", text, re.M).groups()
core = json.load(open(ROOT / "results/paper/core_intervals.json"))["intervals"]["order, Q4_K_M"]; assert abs(core["point"] - float(r[0])) < .001; r = (r[0], core["lo"], core["hi"])  # interval of r: committed by core
name = lambda s: next(v for k, v in NAMES.items() if s.startswith(k))
L = ["% written by paper/scripts/build_table_text_cost.py from results/paper/recount_gguf.txt and core_intervals.json", r"\begin{tabular}{@{}lrrrrr@{}}", r"\toprule",
     r"Model & Tokens & Cache & Weights & Q4\_K\_M & $r$ \\", r"\midrule"]
L += [f"{name(x[0])} & " + " & ".join(x[1:5]) + f" & {float(x[5]):.2f} \\\\" for x in rows]
L += [r"\midrule", "All six & " + " & ".join(t[0] for t in total) + f" & {float(r[0]):.2f} \\\\",
      *(f"95\\% {w} & " + " & ".join(x[i] for x in total) + f" & {float(r[i]):.2f} \\\\" for i, w in ((1, "lower limit"), (2, "upper limit"))), r"\bottomrule", r"\end{tabular}"]
new = "\n".join(L) + "\n"
if "--check" in sys.argv:
    sys.exit(0 if OUT.exists() and OUT.read_text() == new else "tab_text_cost.tex differs from its source")
OUT.write_text(new)
print(new)
