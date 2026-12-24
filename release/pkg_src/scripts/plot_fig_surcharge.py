"""Render Figure 1 (fig_surcharge.pdf and fig_surcharge.png) from freshly derived CSV.

Strips all PDF and PNG identifying metadata so generated artifacts remain anonymous.
"""
import csv
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, GREY, GRID = "#000000", "#777777", "#dddddd"
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"],
    "font.size": 7,
    "pdf.fonttype": 42,
    "axes.linewidth": 0.5,
    "xtick.major.width": 0.5,
    "xtick.major.size": 2,
    "ytick.major.size": 0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.left": False,
})


def render(csv_path: pathlib.Path, out_dir: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path]:
    rows = list(csv.DictReader(open(csv_path, encoding="utf-8")))
    mean = [r for r in rows if r["kind"] == "mean"]
    langs = [r["lang"] for r in mean]
    f = lambda r, k: float(r[k])
    fig, (a, b) = plt.subplots(
        1, 2, figsize=(3.03, 2.15), sharey=True,
        gridspec_kw=dict(width_ratios=[1.25, 1], wspace=0.08, left=0.085, right=0.985, top=0.8, bottom=0.165),
    )
    for y, r in enumerate(mean):
        t, z = f(r, "tokens"), f(r, "rest")
        assert z >= 0, "a negative mean rest cannot be stacked"
        a.barh(-y, t, 0.58, color="#b5b5b5", ec=INK, lw=0.5, zorder=2)
        a.barh(-y, z, 0.58, left=t, color="white", ec=INK, lw=0.5, hatch="//////", zorder=2)
        a.plot([f(r, "lo"), f(r, "hi")], [-y, -y], color="white", lw=2.6, zorder=3)
        a.plot([f(r, "lo"), f(r, "hi")], [-y, -y], color=INK, lw=0.9, zorder=4)
        pts = sorted((q for q in rows if q["kind"] == "model" and q["lang"] == r["lang"]), key=lambda q: q["name"])
        for i, q in enumerate(pts):
            fal = q["family"] == "Falcon3"
            b.plot(
                f(q, "rest"), -y + (i / (len(pts) - 1) - 0.5) * 0.5,
                "D" if fal else "o", ms=3.2 if fal else 2.4,
                mfc=INK if fal else "white", mec=INK, mew=0.5, zorder=3,
            )
        b.plot([z, z], [-y - 0.33, -y + 0.33], color=INK, lw=1.2, zorder=4)
    b.axvline(0, color=INK, lw=0.6, zorder=1)
    a.set_yticks([-i for i in range(len(langs))], langs, fontsize=7)
    a.set_ylim(-len(langs) + 0.45, 0.55)
    a.set_xlim(0, 1.15)
    a.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
    b.set_xticks([-0.6, -0.3, 0, 0.3, 0.6], ["\u22120.6", "\u22120.3", "0", "0.3", "0.6"])
    b.set_xlim(-0.78, 0.76)
    for ax in (a, b):
        ax.grid(axis="x", color=GRID, lw=0.4)
        ax.set_axisbelow(True)
    a.set_title("same text, family mean", fontsize=7, pad=2)
    b.set_title("beyond tokens, each model", fontsize=7, pad=2)
    fig.text(0.535, 0.012, "bits per cached number above English", ha="center", fontsize=7)
    h = [
        plt.Rectangle((0, 0), 1, 1, fc="#b5b5b5", ec=INK, lw=0.5),
        plt.Rectangle((0, 0), 1, 1, fc="white", ec=INK, lw=0.5, hatch="//////"),
        plt.Line2D([], [], marker="D", ls="", ms=3.2, mfc=INK, mec=INK),
    ]
    fig.legend(
        h, ["more tokens", "beyond tokens", "Falcon3"],
        loc="upper center", ncol=3, frameon=False, fontsize=6.5,
        handletextpad=0.4, columnspacing=1.2, borderpad=0.1,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = out_dir / "fig_surcharge.pdf"
    png_path = out_dir / "fig_surcharge.png"
    fig.savefig(pdf_path, metadata={"Creator": None, "Producer": None, "Author": None, "Title": None, "Subject": None, "CreationDate": None})
    fig.savefig(png_path, dpi=200, metadata={"Software": None, "Author": None, "Title": None, "Description": None, "Source": None})
    plt.close(fig)
    return pdf_path, png_path
