#!/usr/bin/env python3
"""One figure for results/2026-12-22_mechanism/REPORT.md (only from committed CSV/JSON files)."""
from __future__ import annotations

import csv
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    root = pathlib.Path("results/2026-12-22_mechanism")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    # (a) block 1 R_att vs model
    b1 = {r["model"]: r for r in csv.DictReader(open(root / "block1/summary.csv", encoding="utf-8")) if r.get("status") == "ok" and r.get("lang") == "en"}
    order = ["qwen2.5-0.5b", "qwen2.5-1.5b", "qwen2.5-3b", "qwen2.5-7b", "qwen2.5-14b", "qwen2.5-32b", "qwen2.5-72b", "qwen2-1.5b"]
    labels = ["0.5B", "1.5B", "3B", "7B", "14B", "32B", "72B", "Qwen2-1.5B"]
    vals = [float(b1[m]["att_ratio_on"]) for m in order if m in b1]
    labs = [l for m, l in zip(order, labels) if m in b1]
    cols = ["#c0392b" if m in ("qwen2.5-0.5b", "qwen2.5-1.5b", "qwen2.5-3b", "qwen2.5-7b") else ("#7f8c8d" if m.startswith("qwen2-") else "#2e86c1") for m in order if m in b1]
    axes[0].bar(range(len(vals)), vals, color=cols)
    axes[0].set_xticks(range(len(vals))); axes[0].set_xticklabels(labs, rotation=45, ha="right", fontsize=8)
    axes[0].set_yscale("log"); axes[0].set_ylabel("R_att layer 0 (q4_0, rot on)")
    axes[0].set_title("(a) layer-0 R_att (rot on) vs model (block 1)")
    # (b) block 2 recovery (rot on)
    p2 = root / "block2/block2_scores.csv"
    if p2.exists():
        rows = list(csv.DictReader(open(p2, encoding="utf-8")))
        arms = ["A1", "A2", "A3", "A4", "A5", "A6"]
        models = ["qwen2.5-0.5b", "qwen2.5-1.5b", "qwen2.5-3b"]
        x = np.arange(len(arms)); w = 0.25
        for i, m in enumerate(models):
            vals, lo, hi = [], [], []
            for arm in arms:
                r = next((r for r in rows if r["model"] == m and r["rot"] == "on" and r["arm"] == arm and r["lang"] == "en"), None)
                if r and r["recovery"] not in ("", "None", None):
                    vals.append(float(r["recovery"])); lo.append(float(r["recovery_lo"])); hi.append(float(r["recovery_hi"]))
                else:
                    vals.append(np.nan); lo.append(np.nan); hi.append(np.nan)
            vals = np.array(vals); lo = np.array(lo); hi = np.array(hi)
            axes[1].bar(x + (i - 1) * w, np.nan_to_num(vals, nan=0.0), width=w, label=m)
            axes[1].errorbar(x + (i - 1) * w, vals, yerr=[np.maximum(0, vals - lo), np.maximum(0, hi - vals)], fmt="none", ecolor="black", capsize=2, lw=0.8)
        axes[1].axhline(0, color="black", lw=0.6); axes[1].axhline(1, color="gray", lw=0.6, ls="--")
        axes[1].set_xticks(x); axes[1].set_xticklabels(arms)
        axes[1].set_ylabel("recovery 1 - rel(A)/rel(A0), EN, rot on")
        axes[1].set_title("(b) simulator interventions (block 2)")
        axes[1].legend(fontsize=7)
    # (c) block 4 A1 on q4_0/f16 across languages
    p4 = root / "block4/block4_scores.csv"
    if p4.exists():
        rows = list(csv.DictReader(open(p4, encoding="utf-8")))
        langs = ["en", "de", "uk", "bg", "pl", "cs", "tr", "el"]
        models = ["qwen2.5-0.5b", "qwen2.5-1.5b", "qwen2.5-3b"]
        for m in models:
            vals = []
            for lg in langs:
                r = next((r for r in rows if r["model"] == m and r["K"] == "q4_0" and r["V"] == "f16" and r["arm"] == "A1" and r["lang"] == lg), None)
                vals.append(float(r["rel"]) if r else np.nan)
            axes[2].plot(langs, vals, marker="o", label=m, ms=4)
        axes[2].set_ylabel("rel(A1, q4_0/f16), %"); axes[2].set_title("(c) A1 across 8 languages (block 4)")
        axes[2].legend(fontsize=7); axes[2].tick_params(axis="x", labelsize=8)
    fig.tight_layout()
    root.mkdir(parents=True, exist_ok=True)
    fig.savefig(root / "fig_mechanism.png", dpi=160)
    fig.savefig(root / "fig_mechanism.pdf")
    print("wrote", root / "fig_mechanism.png")


if __name__ == "__main__":
    main()
