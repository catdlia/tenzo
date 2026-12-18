# LaTeX Skeleton for SlavicNLP 2027 @ EACL 2027

- **Target format:** Official *ACL two-column A4 Proceedings style (`[review]` anonymous submission mode), following [`../SUBMISSION_REQUIREMENTS.md`](../SUBMISSION_REQUIREMENTS.md).
- **Upstream style source & license:** Copied verbatim from [`acl-org/acl-style-files`](https://github.com/acl-org/acl-style-files) at commit `d5adc823ff0f80f98c80405ca0ab66c68e684409`:
  - `acl.sty` — *ACL style package (`\usepackage[review]{acl}` invokes `\bibliographystyle{acl_natbib}` internally).
  - `acl_natbib.bst` — ACL BibTeX style preserving original LPPL (LaTeX Project Public License) copyright headers inside the file.
  - `UPSTREAM_ACL_README.md` — verbatim upstream `README.md` (the upstream repository has no separate `LICENSE` file; `README.md` forbids modifying `acl.sty`/`acl_natbib.bst`).
- **Bibliography symlink:** `references.bib` -> `../references.bib` (`57` primary-source-verified entries; see [`../../results/2026-12-19_pi_llamacpp/CITATION_AUDIT.md`](../../results/2026-12-19_pi_llamacpp/CITATION_AUDIT.md)).
- **Tables import:** `\input{../../results/paper/tables.tex}` in Appendix §A (note: `tables.tex` currently holds 10 wide `tabular` environments without `\label{}` tags; during prose drafting, selected tables should be split or wrapped in `table*` / `\resizebox`).
- **Limitations placement note:** Placed right before `\bibliography{references}` per ACLPUB/ARR specification; confirm with SlavicNLP chairs whether CFP's *"after the references"* wording is also accepted.

## Compilation Status (2026-12-18)

- **Not compiled locally:** TeX toolchain (`latexmk`, `pdflatex`, `xelatex`, `bibtex`) is **not installed** on this host machine (`command -v` returned empty). Per project instructions, TeX was intentionally **not installed** here.
- **Expected build command (on a TeX-equipped host):**
  ```bash
  cd paper/latex
  nice -n 19 latexmk -pdf main.tex
  ```
- Static syntax, balanced braces/environments, package imports, symlink resolution, and absence of committed `.pdf` files were verified via Python script (see [`../../results/2026-12-19_pi_llamacpp/REPORT.md`](../../results/2026-12-19_pi_llamacpp/REPORT.md)).
