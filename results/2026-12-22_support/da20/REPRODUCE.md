# D-A20 verdict (Llama-3.1-8B: PLLuM-8B pol, Krikri-8B ell)

Code `scripts/bits_da20.py` at c7b49029 (ds). Data on branch `agent2/2026-12-24-agy` at 63f12980:
`results/2026-12-24_agy/da20/{llama-3.1-8b,pllum-8b,krikri-8b}/` (Kaggle T4x2, `--split`, legacy32,
measurement code c3abde3c, kernel_meta.json in each dir) and the Krikri memory probe
`results/2026-12-24_agy/da20/probe_krikri/probe_rows5.json`.

```
git archive c7b49029 | tar -x -C code
git archive 63f12980 results/2026-12-24_agy/da20 | tar -x -C data
D=data/results/2026-12-24_agy/da20
cd code/scripts
python -B bits_da20.py verdict \
  --dirs llama-3.1-8b=$D/llama-3.1-8b,pllum-8b=$D/pllum-8b,krikri-8b=$D/krikri-8b \
  --probe-peaks $D/probe_krikri/probe_rows5.json --out verdict.json
```

Peak memory is not recorded in meta (format defect of c3abde3c, `peak_memory_allocated={}`);
the peaks come from the probe (`peaks_source: probe`). Opened once, 26.12.
