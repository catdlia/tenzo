#!/usr/bin/env python3
"""Checks on main.tex that do not need TeX, and a plain-text expansion for readers.

    python3 paper/scripts/lint_paper.py             # exit 1 on an error
    python3 paper/scripts/lint_paper.py --numbers   # also list numerals typed in the prose
    python3 paper/scripts/lint_paper.py --file main_8.tex   # another document in paper/latex
    python3 paper/scripts/lint_paper.py --expand F  # write the text with all macros expanded to F
"""
import collections
import pathlib
import re
import sys

TEX = pathlib.Path(__file__).resolve().parents[1] / "latex"
err = []


def strip(t):
    return re.sub(r"(?<!\\)%.*", "", t)


def inline(t):
    return re.sub(r"\\input\{([^}]+)\}", lambda m: inline(strip((TEX / (m[1] + ("" if m[1].endswith(".tex") else ".tex"))).read_text())), t)


MAIN = sys.argv[sys.argv.index("--file") + 1] if "--file" in sys.argv else "main.tex"
raw = (TEX / MAIN).read_text()
src = inline(strip(raw))
macros = {}
i = 0
for m in re.finditer(r"\\newcommand\{\\([A-Za-z]+)\}(?:\[(\d)\])?\{", src):
    j, d = m.end(), 1
    while d:
        d += {"{": 1, "}": -1}.get(src[j], 0) if src[j - 1] != "\\" else 0
        j += 1
    if m[1] in macros:
        err.append(f"macro defined twice: {m[1]}")
    macros[m[1]] = (int(m[2] or 0), src[m.end():j - 1])
body = src[src.index("\\begin{document}"):]
KNOWN = set("""begin end maketitle section subsection paragraph label ref citep citet textbf textit emph texttt item centering includegraphics columnwidth caption toprule midrule bottomrule
cmidrule multicolumn small scriptsize setlength tabcolsep bibliography appendix mathrm sum ell cdot frac overline operatorname max min quad text le in pm rho ddagger dagger checkmark mathbf times rel w
textcolor title author documentclass usepackage log ln citealp""".split())
KNOWN |= {"subsection", "mathbf", "rlap"}
used = collections.Counter(re.findall(r"\\([A-Za-z]+)", body))
for u in used:
    if u not in macros and u not in KNOWN:
        err.append(f"undefined macro: \\{u}")
# a letters-only macro swallows the following space: "\foo bar" in running text is a typo
for m in re.finditer(r"\\([A-Za-z]+) +(?=[A-Za-z(])", body):
    if m[1] in macros and macros[m[1]][0] == 0 and m[1] not in ("rel",):
        err.append(f"space lost after \\{m[1]}: ...{body[m.start():m.end() + 25]!r}")
labels = re.findall(r"\\label\{([^}]+)\}", body)
for r in set(re.findall(r"\\ref\{([^}]+)\}", body)) - set(labels):
    err.append(f"no label: {r}")
for l, c in collections.Counter(labels).items():
    if c > 1:
        err.append(f"label twice: {l}")
bib = (TEX.parent / "references.bib").read_text()
keys = re.findall(r"^@\w+\{([^,]+),", bib, re.M)
cited = {k.strip() for g in re.findall(r"\\cite[tp]\{([^}]+)\}", body) for k in g.split(",")}
err += [f"not in bib: {k}" for k in cited - set(keys)] + [f"bib key twice: {k}" for k, c in collections.Counter(keys).items() if c > 1]
stack = []
for m in re.finditer(r"\\(begin|end)\{([^}]+)\}", body):
    if m[1] == "begin":
        stack.append(m[2])
    elif not stack or stack.pop() != m[2]:
        err.append(f"environment mismatch at {m[2]}")
if src.replace("\\{", "").replace("\\}", "").count("{") != src.replace("\\{", "").replace("\\}", "").count("}"):
    err.append("unbalanced braces")
if len(re.findall(r"(?<!\\)\$", body)) % 2:
    err.append("odd number of $")
for t in re.findall(r"\\begin\{tabular\}\{((?:[^{}]|\{[^{}]*\})*)\}(.*?)\\end\{tabular\}", body, re.S):
    n = len(re.sub(r"@\{[^}]*\}", "", t[0]))
    for row in t[1].split("\\\\"):
        row = re.sub(r"\\(toprule|midrule|bottomrule|cmidrule(\([lr]+\))?\{[^}]*\})", "", row).strip()
        if row:
            k = len(re.findall(r"(?<!\\)&", row)) + 1 + sum(int(x) - 1 for x in re.findall(r"\\multicolumn\{(\d+)\}", row))
            if k != n:
                err.append(f"table row has {k} of {n} columns: {row[:60]}")
IDENT = r"catdlia|illia|tenzo|kaggle|untitled|/home/|rpi4|\b[0-9a-f]{40}\b|\b\d{1,3}(?:\.\d{1,3}){3}\b|claude/|agent2/"
for f in [TEX / MAIN, TEX / "pending.tex", *sorted((TEX / "generated").glob("*.tex"))]:
    for n, line in enumerate(f.read_text().splitlines(), 1):
        if re.search(IDENT, line, re.I):
            err.append(f"identity string in {f.name}:{n}: {line[:90]}")


def expand(t):
    for _ in range(8):
        new = re.sub(r"\\([A-Za-z]+)(\{\})?", lambda m: macros[m[1]][1] if m[1] in macros and macros[m[1]][0] == 0 else m[0], t)
        new = re.sub(r"\\(eXIII|ownertodo|zoo|pendingmark)\{((?:[^{}]|\{[^{}]*\})*)\}", lambda m: macros[m[1]][1].replace("#1", m[2]) if m[1] != "pendingmark" else f"[{m[2]}]", new)
        if new == t:
            break
        t = new
    return t


text = expand(body)
main = text[:text.index("\\section*{Limitations}")]
words = len(re.findall(r"[A-Za-z][A-Za-z'-]+", re.sub(r"\\begin\{(table|figure)\*?\}.*?\\end\{\1\*?\}", "", re.sub(r"\\(cite[tp]|ref|label)\{[^}]*\}", "x", main), flags=re.S)))
print(f"{len(cited)} entries cited, {len(macros)} macros, about {words} words before Limitations, pending marks: {len(re.findall('TODO', text))}")
unused_bib = len(set(keys) - cited)
print(f"{unused_bib} bibliography entries are not cited (BibTeX leaves them out)")
if "--numbers" in sys.argv:
    prose = re.sub(r"\\(cite[tp]|ref|label|input|includegraphics\[[^]]*\])\{[^}]*\}", "", body)
    for line in prose.splitlines():
        hits = re.findall(r"(?<![A-Za-z\\_{.-])\d[\d.,{}]*(?:K|B)?", line)
        if hits:
            print("  ", hits, "|", line.strip()[:110])
if "--expand" in sys.argv:
    pathlib.Path(sys.argv[sys.argv.index("--expand") + 1]).write_text(text)
print("\n".join("ERROR " + e for e in err) or "no errors")
sys.exit(bool(err))
