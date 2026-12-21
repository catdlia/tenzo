# LaTeX Skeleton for SlavicNLP 2027 @ EACL 2027

- **Target format:** Official *ACL two-column A4 Proceedings style (`[review]` anonymous submission mode), following [`../SUBMISSION_REQUIREMENTS.md`](../SUBMISSION_REQUIREMENTS.md).
- **Upstream style source & license:** Copied verbatim from [`acl-org/acl-style-files`](https://github.com/acl-org/acl-style-files) at commit `d5adc823ff0f80f98c80405ca0ab66c68e684409`:
  - `acl.sty` — *ACL style package (`\usepackage[review]{acl}` invokes `\bibliographystyle{acl_natbib}` internally).
  - `acl_natbib.bst` — ACL BibTeX style preserving original LPPL (LaTeX Project Public License) copyright headers inside the file.
  - `UPSTREAM_ACL_README.md` — verbatim upstream `README.md` (the upstream repository has no separate `LICENSE` file; `README.md` forbids modifying `acl.sty`/`acl_natbib.bst`).
- **Bibliography symlink:** `references.bib` -> `../references.bib`; check of every cited entry: [`../CITATION_CHECK.md`](../CITATION_CHECK.md).

## Files

- `main.tex`: the paper. `pending.tex`: results that do not exist yet (E13, new models), printed in red.
- `generated/`: macros and tables, `python3 paper/scripts/build_paper_assets.py` (`--check` compares). Source: `results/paper/numbers_v2.json`.
- `figures/`: `python3 paper/scripts/plot_paper_figures.py` from `paper/data/*.csv`.
- `python3 paper/scripts/lint_paper.py`: undefined macros, labels, citations, braces, table columns, identity strings.

## Build

TeX is not installed on the authoring machine, so **the PDF has not been built and the page count is not checked**.
On a machine with TeX Live (packages: latex-extra, fonts-extra for `inconsolata`):

```bash
cd paper/latex && latexmk -pdf main.tex
pdfinfo main.pdf | grep Pages && grep -c Overfull main.log
```

Or upload `paper/latex/` to Overleaf with `references.bib` as a real file instead of the symlink.
