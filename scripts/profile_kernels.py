#!/usr/bin/env python3
"""Aggregate KPROF lines (TENZO_KPROF=1) of several runs into a per-kernel share table.
Usage: profile_kernels.py <out.csv> <run1.log> [run2.log ...]   (logs = stdout of tenzo-inference --bench-pp P --bench-tg N)"""
import csv, re, statistics as st, sys

out, logs = sys.argv[1], sys.argv[2:]
runs, tps = [], []
for p in logs:
    t = open(p, errors="replace").read()
    rows = {(m[1], m[2]): int(m[4]) for m in re.finditer(r"KPROF,(\w+),(\w+),(\d+),(\d+)", t)}
    f = dict(kv.split("=") for kv in re.search(r"BENCH_FAIR,(.*)", t)[1].split(","))
    runs.append((rows, int(f["tg_tokens"]), float(f["tg_ms"])))
    tps.append(float(f["tg_tps"]))
kernels = sorted({k for r, _, _ in runs for (ph, k) in r if ph == "decode"}, key=lambda k: -runs[0][0][("decode", k)])
with open(out, "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["kernel", "n_runs", "ms_per_token_median", "share_median", "share_min", "share_max"])
    for k in kernels:
        ms = [r[("decode", k)] / 1e6 / n for r, n, _ in runs]
        sh = [r[("decode", k)] / sum(v for (ph, _), v in r.items() if ph == "decode") for r, _, _ in runs]
        w.writerow([k, len(runs), f"{st.median(ms):.4f}", f"{st.median(sh):.4f}", f"{min(sh):.4f}", f"{max(sh):.4f}"])
    cov = [sum(v for (ph, _), v in r.items() if ph == "decode") / 1e6 / t for r, _, t in runs]
    w.writerow(["_covered_of_wall", len(runs), "", f"{st.median(cov):.4f}", f"{min(cov):.4f}", f"{max(cov):.4f}"])
    w.writerow(["_decode_tok_s", len(runs), f"{st.median(tps):.3f}", "", f"{min(tps):.3f}", f"{max(tps):.3f}"])
print(open(out).read())
