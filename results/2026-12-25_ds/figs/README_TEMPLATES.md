# Figure templates D-A16/D-A17/D-A20/D-A21 (synthetic only)

These scripts follow the style of `plot_da12.py`–`plot_da14.py` (blue effect, red 0.12 threshold,
95% CI error bars, dpi 160). They never open real unreleased data by default and do not write into
the repository.

- `plot_da16_template.py` — prepared earlier; takes `--base-dir/--runs/--out` for synthetic or future data.
- `plot_da17_template.py --selftest` — writes a synthetic PNG/PDF into a fresh directory under `/tmp/opencode/`.
- `plot_da20_template.py --selftest` — same for the fifth Llama-3.1-8B sibling pair PLLuM/Krikri.
- `plot_da21_template.py --selftest` — same for the French/German D-A21 pair.

The `--input JSON --out PNG` mode of D-A17/D-A20/D-A21 plots an already-computed analysis JSON;
the expected schema is documented in each script's docstring. With no arguments each script prints
its help and writes nothing.

Реальний D-A16 (перша база) побудовано з `recount_first_base.json`: `plot_da16.py` → `fig_da16_base1.{pdf,png}`.

Реальні перерахунки: `plot_da9.py` → `fig_da9.{pdf,png}` (з `da9/recount_da9.json`); `plot_da18.py` → `fig_da18.{pdf,png}` (з `da18_da19/recount_da18.json`); `plot_da16.py` → `fig_da16_base1.{pdf,png}`.
