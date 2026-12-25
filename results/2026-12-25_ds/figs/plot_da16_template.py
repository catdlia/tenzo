#!/usr/bin/env python3
"""D-A16 figure template (no real data opened here).

Usage once numbers are open:
  python3 plot_da16_template.py --base-dir DIR --runs UK-1=DIR,UK-2=DIR,BG-1=DIR[,BG-2=DIR] --out PNG
Reads only D-A16 raw windows.csv/meta.json; optional panel shows E (mean + 95% CI), N (max|N|)
and the threshold 0.12 for each corpus. Without arguments it prints this help and writes nothing.
"""
import argparse, importlib.util, pathlib
HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[2]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-dir"); ap.add_argument("--runs"); ap.add_argument("--out")
    ap.add_argument("--corpora", default="ntrex:eng,ukr,deu,pol,ces,bul,tur,ell;wmt24pp:eng,ukr,bul,pol")
    a = ap.parse_args()
    if not (a.base_dir and a.runs and a.out):
        print(__doc__)
        print("Template ready; D-A16 real data must not be opened before core's letter.")
        return
    spec = importlib.util.spec_from_file_location("recount_da16", ROOT / "results/2026-12-25_ds/da16/recount_da16.py")
    R = importlib.util.module_from_spec(spec); spec.loader.exec_module(R)
    runs = dict(x.split("=", 1) for x in a.runs.split(","))
    corp = {}
    for part in a.corpora.split(";"):
        c, ls = part.split(":", 1); corp[c] = [x.strip() for x in ls.split(",") if x.strip()]
    res = R.analyze(pathlib.Path(a.base_dir), runs, corp, log=print)
    if not res.get("gates", {}).get("passed"):
        raise SystemExit("D-A16 gates failed; no figure written")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(corp), figsize=(4.2 * len(corp), 3.0), sharey=True, squeeze=False)
    for ax, c in zip(axes[0], corp):
        sec = res["corpora"][c]
        for x, key, lab in ((0, "E", "E"), (1, "E_minus_maxN", "E - max|N|"), (2, "N_uk", "N_uk")):
            q = sec[key]
            ax.errorbar(x, q["point"], yerr=[[q["point"] - q["lo"]], [q["hi"] - q["point"]]], fmt="o", capsize=3, color="#2166ac" if key != "E_minus_maxN" else "#b2182b")
        ax.axhline(0, color="k", lw=0.7, ls=":")
        ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["E", "E-max|N|", "N_uk"], fontsize=8)
        ax.set_title(f"{c}: {sec['verdict']}", fontsize=9); ax.set_xlabel("bits, 95% CI", fontsize=8); ax.grid(axis="y", alpha=0.25)
    fig.suptitle("D-A16 controlled adaptation: E and replication spread", fontsize=10)
    fig.tight_layout(); fig.savefig(a.out); fig.savefig(pathlib.Path(a.out).with_suffix(".pdf"))
    print("wrote", a.out)

if __name__ == "__main__":
    main()
