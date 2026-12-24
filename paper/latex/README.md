# LaTeX Skeleton for SlavicNLP 2027 @ EACL 2027

- **Target format:** Official *ACL two-column A4 Proceedings style (`[review]` anonymous submission mode), following [`../SUBMISSION_REQUIREMENTS.md`](../SUBMISSION_REQUIREMENTS.md).
- **Upstream style source & license:** Copied verbatim from [`acl-org/acl-style-files`](https://github.com/acl-org/acl-style-files) at commit `d5adc823ff0f80f98c80405ca0ab66c68e684409`:
  - `acl.sty` — *ACL style package (`\usepackage[review]{acl}` invokes `\bibliographystyle{acl_natbib}` internally).
  - `acl_natbib.bst` — ACL BibTeX style preserving original LPPL (LaTeX Project Public License) copyright headers inside the file.
  - `UPSTREAM_ACL_README.md` — verbatim upstream `README.md` (the upstream repository has no separate `LICENSE` file; `README.md` forbids modifying `acl.sty`/`acl_natbib.bst`).
- **Bibliography symlink:** `references.bib` -> `../references.bib`; check of every cited entry: [`../CITATION_CHECK.md`](../CITATION_CHECK.md).

## Files

- `main.tex`: skeleton of the four-page paper (`../outline_4.md`): real figure 1 and table 1, points instead of prose. The earlier long draft: `git show db1d3620:paper/latex/main.tex`.
- `generated/tab_text_cost.tex`: table 1, `python3 paper/scripts/build_table_text_cost.py` (`--check` compares). Source: `results/paper/recount_gguf.txt`. The other files in `generated/` belong to the earlier draft.
- `main_8.tex`: skeleton of the eight-page paper (`../outline_8_train.md`, guide `../WRITE_ME.md`): tables 1 and 2, figures 1 and 2, points instead of prose. Table 1: `scripts/sibling_table.py`, then `paper/scripts/build_table_siblings.py`. Check: `lint_paper.py --file main_8.tex`.
- `figures/fig_who_pays_*.pdf`: drawn in another branch (commit 008d79cf); its data checked by `scripts/check_fig_who_pays.py`.
- `figures/`: `python3 paper/scripts/plot_paper_figures.py` from `paper/data/*.csv`; `main.tex` uses only `fig_surcharge`.
- `pending.tex`: red marks for the authors.
- `python3 paper/scripts/lint_paper.py`: undefined macros, labels, citations, braces, table columns, identity strings.

## Build

Built on 2026-12-24 with pdfTeX from a temporary TinyTeX (packages beyond its base: `inconsolata`, `lineno`, `upquote`); TeX is not installed on the authoring machine. The PDF is not committed.

```bash
cd paper/latex && latexmk -pdf main.tex
pdfinfo main.pdf | grep Pages && grep -c Overfull main.log
```

Or upload `paper/latex/` to Overleaf with `references.bib` as a real file instead of the symlink.
