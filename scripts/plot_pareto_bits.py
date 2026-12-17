#!/usr/bin/env python3
"""Plot for T51: R (UK - EN relative loss, pp, 95% CI) vs effective KV bits at ctx 512, from
pareto_bits_disparity.csv (scripts/analyze_pareto_bits.py). INT8 (8.125 bits, R ~ 0) is drawn as a note, not a point,
so the low-bit region stays readable. Palette: validated categorical order #257de0, #00b894, #f47230."""
import argparse, csv, pathlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parents[1]
STYLE = {  # family -> (color, marker, legend label)
    "token window": ("#257de0", "o", "window policy: tokens"),
    "fertility-scaled token window": ("#257de0", "^", "window policy: tokens scaled by fertility"),
    "character window": ("#257de0", "s", "window policy: characters"),
    "more bits in V": ("#00b894", "h", "more bits in V (K ternary)"),
    "more bits in K": ("#f47230", "D", "more bits in K (S13)"),
}
# direct labels only where they do not collide; offsets in points
LABELS = {"S3 r32": (-38, 8), "S3 r32/54": (8, -12), "S3 C240": (8, -4), "S13 (K INT4)": (8, 4),
          "V-only C120": (-30, 10), "S3V2 (V 2-bit)": (8, 4), "S3V3 (V 3-bit)": (8, 4), "S3V4 (V 4-bit)": (8, 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/2026-12-02_coordinator/pareto_preview")
    a = ap.parse_args()
    d = ROOT / a.dir
    rows = list(csv.DictReader(open(d / "pareto_bits_disparity.csv")))
    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=150)
    ax.axhline(0, color="#9aa0a6", lw=0.8, zorder=0)
    seen = set()
    for r in rows:
        if r["family"] not in STYLE:
            continue
        c, m, lab = STYLE[r["family"]]
        x, y, lo, hi = float(r["bits"]), float(r["R_pp"]), float(r["R_lo"]), float(r["R_hi"])
        ax.vlines(x, lo, hi, color=c, lw=1.0, alpha=0.45, zorder=2)
        ax.plot(x, y, m, ms=7.5, color=c, mec="white", mew=1.0, label=None if lab in seen else lab, zorder=3)
        seen.add(lab)
        if r["label"] in LABELS:
            name = r["label"] + (" (K INT8)" if r["label"] == "V-only C120" else "")
            ax.annotate(name, (x, y), xytext=LABELS[r["label"]], textcoords="offset points", fontsize=7.5, color="#3c4043")
    front = sorted([r for r in rows if r["pareto"] == "True" and r["family"] in STYLE], key=lambda r: float(r["bits"]))
    if len(front) > 1:
        ax.plot([float(r["bits"]) for r in front], [float(r["R_pp"]) for r in front], color="#257de0", lw=1, ls="--", zorder=2)
    i8 = [r for r in rows if r["family"] == "reference"]
    if i8:
        ax.text(0.99, 0.03, f"INT8 KV (8.125 bits): R = {abs(float(i8[0]['R_pp'])) if abs(float(i8[0]['R_pp'])) < 0.005 else float(i8[0]['R_pp']):.2f} pp", transform=ax.transAxes,
                ha="right", va="bottom", fontsize=7.5, color="#3c4043")
    ax.set_xlabel("effective bits per K/V element at 512 tokens (mean of EN and UK)")
    ax.set_ylabel("R = UK − EN relative loss (pp), 95% CI")
    ax.set_title("BitNet, FLORES-32: bits vs language disparity", fontsize=10, loc="left")
    ax.grid(axis="y", color="#e8eaed", lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(fontsize=7.5, frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(d / "pareto_bits_disparity.png")
    print("wrote", d / "pareto_bits_disparity.png")


if __name__ == "__main__":
    main()
