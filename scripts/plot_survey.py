#!/usr/bin/env python3
"""Plot R (pp) against rel_EN (%) from table_survey.csv (and optionally table_realkv.csv reference points)."""
import csv
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

RUN = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "results/2026-12-19_survey")
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

ARCH = {
    "qwen3-8b-base": "qk_norm",
    "qwen3-8b-base-nobos": "qk_norm",
    "olmo-2-1124-7b": "qk_norm",
    "gemma-3-12b-it": "qk_norm",
    "mamaylm-gemma-3-12b-it-v1.0": "qk_norm",
    "lapa-v0.1.2-instruct": "qk_norm",
    "lapa-12b-pt": "qk_norm",
    "llama-3.1-8b": "no_bias_no_qknorm",
    "mistral-7b-v0.3": "no_bias_no_qknorm",
    "eurollm-9b-instruct": "no_bias_no_qknorm",
    "spectra-floatlm-1.5b": "no_bias_no_qknorm",
    "spectra-floatlm-2.4b": "no_bias_no_qknorm",
    "spectra-trilm-1.5b": "ternary",
    "spectra-trilm-2.4b": "ternary",
    "qwen2.5-1.5b": "bias_qkv",
    "qwen2.5-7b": "bias_qkv",
    "gemma-2-9b-it": "no_bias_no_qknorm",
    "mamaylm-gemma-2-9b-it-v0.1": "no_bias_no_qknorm",
    "bggpt-gemma-2-9b-it-v1.0": "no_bias_no_qknorm",
}
COL = {
    "qk_norm": "#257de0",
    "no_bias_no_qknorm": "#00b894",
    "ternary": "#f47230",
    "bias_qkv": "#d63031",
}
LABEL = {
    "qk_norm": "QK-norm, no QKV bias",
    "no_bias_no_qknorm": "No QKV bias, no QK-norm",
    "ternary": "Ternary weights (TriLM)",
    "bias_qkv": "QKV bias (T53 Qwen2.5 ref)",
}
WMARK = {"q8_0": "o", "q4_k_m": "s", "q3_k_m": "^", "f16": "D", "tq2_0": "*"}
plt.rcParams.update({
    "font.size": 8.5, "text.color": INK, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": "#bdbdbd", "axes.linewidth": 0.8,
})


def load_csv(p: pathlib.Path, source: str):
    if not p.exists():
        return []
    out = []
    for r in csv.DictReader(open(p, encoding="utf-8")):
        if (r["type_k"], r["type_v"]) == ("f16", "f16"):
            continue
        if r.get("v2_status") == "failed":
            continue
        r["_source"] = source
        out.append(r)
    return out


def is_rot_off(backend: str) -> bool:
    return (backend or "").lower().endswith("-norot")


def main() -> int:
    rows = load_csv(RUN / "table_survey.csv", "survey")
    realkv_p = RUN.parent / "2026-12-19_realkv" / "table_realkv.csv"
    ref_rows = load_csv(realkv_p, "realkv")
    all_rows = rows + ref_rows
    if not all_rows:
        print("no valid non-baseline rows to plot")
        return 1

    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    ax.grid(True, color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.axhline(0, color="#bdbdbd", lw=0.9)
    ax.axvline(1.0, color="#d0d0d0", lw=0.9, ls="--")

    for r in all_rows:
        cls = ARCH.get(r["model"], "no_bias_no_qknorm")
        mk = WMARK.get(r["wtype"].lower(), "o")
        roff = is_rot_off(r.get("backend", ""))
        x = float(r["rel_en_pp"])
        y = float(r["R_pp"])
        y_lo = max(0.0, y - float(r["R_pp_lo"]))
        y_hi = max(0.0, float(r["R_pp_hi"]) - y)
        alpha = 0.38 if r["_source"] == "realkv" else 0.78
        ax.errorbar(
            x, y, yerr=[[y_lo], [y_hi]],
            fmt=mk, color=COL[cls], ms=5.0 if r["_source"] == "survey" else 4.2,
            mfc="white" if roff else COL[cls],
            mec=COL[cls] if roff else "white",
            mew=0.9 if roff else 0.6,
            elinewidth=0.8, alpha=alpha, capsize=0,
            zorder=4 if roff else (3 if r["_source"] == "survey" else 2),
        )

    ax.set_xscale("symlog", linthresh=1.0)
    ax.set_yscale("symlog", linthresh=1.0)
    ax.set_xlabel("English relative NLL loss, % (symlog, threshold 1%)")
    ax.set_ylabel("Language disparity R = rel_L − rel_EN, pp (symlog)")
    ax.set_title("Cross-linguistic disparity R vs English NLL loss across real llama.cpp configurations", loc="left", fontsize=9.5, color=INK)

    handles = [Line2D([], [], color=COL[k], marker="o", ls="", ms=6, label=LABEL[k]) for k in COL]
    handles += [Line2D([], [], color=INK2, marker=WMARK[w], ls="", ms=5.5, label=f"w={w}") for w in ("q8_0", "q4_k_m", "q3_k_m", "f16", "tq2_0")]
    handles += [
        Line2D([], [], color=INK2, marker="o", mfc=INK2, mec="white", ls="", ms=5.5, label="rot on"),
        Line2D([], [], color=INK2, marker="o", mfc="white", mec=INK2, mew=0.9, ls="", ms=5.5, label="rot off"),
    ]
    ax.legend(handles=handles, loc="upper left", ncol=2, frameon=False, fontsize=7.5)
    fig.text(0.5, 0.01, "Dashed line: rel_EN = 1% inclusion threshold for E11; bars: 95% paired bootstrap CI; faded = T53 ref; hollow = rot off",
             ha="center", fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    out = RUN / "fig_survey_R_vs_rel_en"
    csv_cols = [
        "source", "arch_class", "rot_mode", "corpus", "language", "model", "backend", "wtype",
        "type_k", "type_v", "rel_en_pp", "rel_en_pp_lo", "rel_en_pp_hi",
        "R_pp", "R_pp_lo", "R_pp_hi", "kappa", "phi",
    ]
    with open(str(out) + ".csv", "w", newline="", encoding="utf-8") as cf:
        w = csv.DictWriter(cf, fieldnames=csv_cols)
        w.writeheader()
        for r in all_rows:
            row = {k: r.get(k, "") for k in csv_cols}
            row["source"] = r["_source"]
            row["arch_class"] = ARCH.get(r["model"], "no_bias_no_qknorm")
            row["rot_mode"] = "off" if is_rot_off(r.get("backend", "")) else "on"
            w.writerow(row)
    fig.savefig(str(out) + ".png", dpi=200)
    fig.savefig(str(out) + ".pdf")
    print("wrote", str(out) + ".png", "and", str(out) + ".csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
