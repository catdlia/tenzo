# Anonymous Reproduction Package

This archive contains the analysis code, sanitized per-window numeric sums, and plotting script needed to reproduce the numbers and Figure 1 of both the 4-page and 8-page paper forms (including all three sibling pairs 4B/9B/7B, updated 9-pair D2, placebo, anchor-free and output-sensitivity controls) completely offline (CPU only, no network access, no git repository required).

No corpus text, no token IDs, and no model weights are included. Only per-window numeric sums (`n`, `kl`, `nfp`, `top1`, etc.), window indices, character totals, and model metadata are bundled.

## Quick Start (Offline After Installing Packages)

Requires Python 3.10+ and the three packages listed in `requirements.txt` (`numpy`, `scipy`, `matplotlib`).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# After installation, no network access is needed:
python3 reproduce.py
```

`reproduce.py` recomputes every bundled metric directly from raw per-window sums in `data/`, regenerates `derived/fig_surcharge.csv`, `derived/fig_kl_bits.csv`, `derived/fig_who_pays_{ntrex,wmt24pp}.csv`, `figures/fig_surcharge.{pdf,png}`, and `figures/fig_who_pays_{ntrex,wmt24pp}.{pdf,png}`, writes `derived/reproduction_report.json`, and prints a comparison table (`ID | Metric | Expected | Got | Match`).

Expected runtime: roughly 15–40 seconds on a modern laptop CPU (mostly bootstrap resampling).

## Package Layout

- `reproduce.py` — single entry point verifying all bundled numbers and generating Figure 1.
- `expected_numbers.json` — reference values and comparison tolerances for every row of the paper's numbers table.
- `MANIFEST.json` — anonymous summary of bundled file counts and compression metadata.
- `QUANTIZER.md` — one-page specification of the cache and weight quantizer used in the simulator, with numeric check values.
- `DATA_AND_MODEL_LICENSES.md` — upstream licenses for all evaluation corpora and pretrained models.
- `LICENSE` — Apache-2.0 license covering the code in this package.
- `requirements.txt` — minimal Python dependencies (`numpy`, `scipy`, `matplotlib`).
- `scripts/` — self-contained analysis and plotting modules (`local_store.py`, `metrics_core.py`, `section_ab.py`, `section_cd.py`, `section_e.py`, `section_fg.py`, `plot_fig_surcharge.py`, `plot_fig_who_pays.py`).
- `data/` — per-window numeric sums (`windows.csv.gz` uses deterministic gzip with empty filename and zero timestamp) and sanitized metadata JSONs.
  - `data/cache/support/` — Pool A support study cache sums and 7B/4B sibling pairs (`bielik-7b`, `leolm-7b`, `mamaylm-4b`, `bggpt-4b`).
  - `data/cache/b1/` — Rule B1 pool sums (12 healthy models plus rotation replicates).
  - `data/cache/pool_extra/` — supplementary Pool A cache sums.
  - `data/cache/large_models/` — 10–14B models and the 27B exception.
  - `data/cache/siblings_9b/` — 9B sibling pair and base across three rotations.
  - `data/weights/gguf/` — real `llama.cpp` weight-format sums (including the failed fp16 Granite run and passed fp32 rerun).
  - `data/weights/siblings_sim/` — simulated weight sibling sums.
  - `data/weights/pool_sim/` — simulated weight grid sums for the 6-model validation pool.
  - `data/meta/` — character counts (`ids_meta.json`), `p2_extra.csv`, `pairs.csv`, `ADAPT_PAIRS.csv`, `LANG_SUPPORT.csv`.
  - `data/needle/` — per-answer official accuracy table for the needle retrieval check (`scores.csv`).
  - `data/plans/engine_kl/` — per-window KL sums for per-layer KV-cache plans measured in `llama.cpp`.
  - `data/plans/sim_data/` — per-window KL sums for per-layer KV-cache plans measured in the simulator.

## What Is Not Bundled

- Item `E16` (7B sibling pair simulated weights) is marked `UNBUNDLED` pending completion of the measurement; `scripts/section_e.py` computes it automatically once bundled under `data/weights/siblings_7b_sim/`.
- Item `H1` (earlier `flores32` simulator-vs-`llama.cpp` sanity check on three models with `q4_0`/`q8_0`/`f16` KV cache) is marked `UNBUNDLED` in `reproduce.py` because its source per-token text logs come from an earlier measurement archive omitted to keep this package compact.
- Raw text, token ID files (`.ids`), binned histograms (`bins.csv`), sensitivity matrices (`sens_*.csv`), `.npz` dumps, and model weights/GGUF files are intentionally excluded.

## Licenses

- Code in this package: **Apache-2.0** (`LICENSE`).
- Third-party corpora and models: see `DATA_AND_MODEL_LICENSES.md`.
