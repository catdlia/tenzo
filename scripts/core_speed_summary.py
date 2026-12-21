#!/usr/bin/env python3
"""Median and quartiles of the hand/mlir time ratio (kernel_bench.csv) and of decode speed (e2e_kernels.csv).
Usage: core_speed_summary.py <dir>  -> <dir>/kernel_ratio.csv, <dir>/e2e_ratio.csv"""
import csv, statistics as st, sys, os
d = sys.argv[1]
def q(v): a, m, b = st.quantiles(v, n=4, method="inclusive"); return m, a, b
def group(rows, key):
    g = {}
    for r in rows: g.setdefault(key(r), []).append(r)
    return g
p = f"{d}/kernel_bench.csv"
if os.path.exists(p):
    with open(f"{d}/kernel_ratio.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow("kernel rows K n hand_ns_median mlir_ns_median ratio_median ratio_q1 ratio_q3".split())
        for k, rs in group(csv.DictReader(open(p)), lambda r: (r["kernel"], r["rows"], r["K"])).items():
            h = [float(r["hand_ns"]) for r in rs]; m = [float(r["mlir_ns"]) for r in rs]
            w.writerow([*k, len(rs), f"{st.median(h):.0f}", f"{st.median(m):.0f}", *(f"{x:.3f}" for x in q([a / b for a, b in zip(h, m)]))])
    print(open(f"{d}/kernel_ratio.csv").read())
p = f"{d}/e2e_kernels.csv"
if os.path.exists(p):
    g = group(csv.DictReader(open(p)), lambda r: r["kernels"])
    base = st.median(float(r["tg_tps"]) for r in g["hand"])
    with open(f"{d}/e2e_ratio.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow("kernels n tg_tps_median tg_q1 tg_q3 tg_vs_hand pp_tps_median".split())
        for k, rs in g.items():
            m, a, b = q([float(r["tg_tps"]) for r in rs])
            w.writerow([k, len(rs), f"{m:.2f}", f"{a:.2f}", f"{b:.2f}", f"{m / base:.3f}", f"{st.median(float(r['pp_tps']) for r in rs):.2f}"])
    print(open(f"{d}/e2e_ratio.csv").read())
