#!/usr/bin/env python3
"""Build windows.csv (variant a only) from the per-run csv files that bits_measure.py writes beside its npz, for runs whose npz stay outside git.

    python scripts/bits_csv_to_windows.py DIR        DIR/<corpus>_<lang>.csv -> DIR/windows.csv and an empty DIR/bins.csv
    python scripts/bits_csv_to_windows.py check DIR OLD    build from DIR and compare with the committed OLD/windows.csv (variant a)
Variant a holds the sums over all scored positions of a window, which the per-run csv already has. Variant b needs positions, so it is left out.
"""
import csv
import pathlib
import sys

COLS = ("corpus", "variant", "lang", "partner", "scheme", "window", "n", "kl", "dh", "ek", "ev", "top1", "nfp", "nq")


def rows(d):
    out = []
    for p in sorted(d.glob("*_*.csv")):
        if p.name in ("windows.csv", "bins.csv", "tokens_summary.csv"):
            continue
        for r in csv.DictReader(open(p)):
            out.append([r["corpus"], "a", r["lang"], "", r["scheme"], r["window"], r["n"], r["kl_sum"], r["dh_rel_sum"], r["ek_sum"], r["ev_sum"], r["top1_changes"], repr(-float(r["lp_fp_sum"])), repr(-float(r["lp_q_sum"]))])
    return out


if __name__ == "__main__":
    if sys.argv[1] == "check":
        new = {tuple(r[:6]): r[6:] for r in rows(pathlib.Path(sys.argv[2]))}
        old = {tuple(r[c] for c in COLS[:6]): [r[c] for c in COLS[6:]] for r in csv.DictReader(open(pathlib.Path(sys.argv[3]) / "windows.csv")) if r["variant"] == "a"}
        common = new.keys() & old.keys()
        worst = max(abs(float(a) - float(b)) / max(abs(float(b)), 1e-12) for k in common for a, b in zip(new[k], old[k]) if float(b) != 0 or float(a) != 0)
        print("rows compared", len(common), "| of the new", len(new), "| largest relative difference", f"{worst:.1e}")
    else:
        d = pathlib.Path(sys.argv[1])
        with open(d / "windows.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(COLS)
            w.writerows(rows(d))
        (d / "bins.csv").write_text("corpus,variant,lang,scheme,window,bin,n,kl\n")
        print("windows.csv:", sum(1 for _ in open(d / "windows.csv")) - 1, "rows")
