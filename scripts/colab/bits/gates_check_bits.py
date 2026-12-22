#!/usr/bin/env python3
"""Section-6 gates of COLAB_JOB.md on the collected raw csvs of one model run (laptop side, descriptive only - the
instruction says a large KL or a non-monotonic curve is never a reason to restart or drop a model):

  - every `fp` row has kl_sum = 0;
  - `noq` is at least 1000x smaller than `u16` (per corpus and language, pooled over windows);
  - if the grid has `u4` and `u256`: `u4` is at least 100x larger than `u256` (queue-1 grids);
  - if the grid has `u64` but no `u4`/`u256` (queue-2 grids): `u8` is larger than `u64`;
  - meta.json per run: eager_max_abs_dlp <= 1e-3 and |eager_mean_kl| <= 1e-8 (empty in .rot runs - as intended).

    gates_check_bits.py --dir results/2026-12-22_bits_colab/bits/<model>.legacy32[...]
"""
import argparse
import csv
import json
import pathlib

ap = argparse.ArgumentParser()
ap.add_argument("--dir", required=True)
a = ap.parse_args()
d = pathlib.Path(a.dir)
meta = json.loads((d / "meta.json").read_text())
fails = []

for run, r in sorted(meta.get("runs", {}).items()):
    e1, e2 = r.get("eager_max_abs_dlp"), r.get("eager_mean_kl")
    if e1 is not None and e1 > 1e-3:
        fails.append(f"{run}: eager_max_abs_dlp {e1} > 1e-3")
    if e2 is not None and abs(e2) > 1e-8:
        fails.append(f"{run}: |eager_mean_kl| {e2} > 1e-8")

by_pair = {}
for f in sorted(d.glob("*.csv")):
    for r in csv.DictReader(open(f)):
        key = (r["corpus"], r["lang"], r["scheme"])
        t = by_pair.setdefault(key, [0.0, 0])
        t[0] += float(r["kl_sum"])
        t[1] += int(r["n"])
for (corpus, lang, scheme), (kl, n) in sorted(by_pair.items()):
    if scheme == "fp" and kl != 0.0:
        fails.append(f"{corpus}/{lang}: fp kl_sum {kl} != 0")
schemes = sorted({s for (_, _, s) in by_pair})
for (corpus, lang) in sorted({(c, l) for (c, l, _) in by_pair}):
    get = lambda s: by_pair.get((corpus, lang, s), [0.0, 0])[0]  # noqa: E731
    noq, u16 = get("noq"), get("u16")
    if noq > 0 and u16 / noq < 1000:
        fails.append(f"{corpus}/{lang}: noq not 1000x smaller than u16 ({u16 / noq:.1f}x)")
    if "u4" in schemes and "u256" in schemes:
        u4, u256 = get("u4"), get("u256")
        if u256 > 0 and u4 / u256 < 100:
            fails.append(f"{corpus}/{lang}: u4 not 100x larger than u256 ({u4 / u256:.1f}x)")
    if "u64" in schemes and "u4" not in schemes:
        if get("u8") <= get("u64"):
            fails.append(f"{corpus}/{lang}: u8 not larger than u64")
print(f"{d.name}: {len(meta.get('runs', {}))} runs, {len(by_pair)} (corpus,lang,scheme) cells, schemes {schemes}")
for f in fails:
    print("GATE FAIL:", f)
print("GATES", "PASS" if not fails else f"FAIL ({len(fails)})")
