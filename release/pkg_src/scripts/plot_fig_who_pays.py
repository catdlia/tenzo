#!/usr/bin/env python3
"""Render the 'who pays' sibling decomposition figure (NTREX and WMT24++).

For each sibling pair and taught language, plots half*log2(KL_model / KL_base)
at 16 uniform cache levels (variant a, rotation 0) with the base model at 0:
  - taught model (solid dark bar, filled circle)
  - sibling trained on the other language (hatched white bar, open diamond)
On 4B, both IT (gemma-3-4b-it) and PT (gemma-3-4b-pt) bases are shown on NTREX.
WMT24++ is rendered separately (gemma-3-4b-pt is NTREX-only).

Reads only bundled package data via local_store.py and strips all PDF/PNG metadata.
"""
import argparse
import csv
import pathlib
import sys

sys.dont_write_bytecode = True

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

if str(pathlib.Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import local_store as store

INK, DARK_BAR, GRID = "#000000", "#4a4a4a", "#d9d9d9"
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"],
    "font.size": 6.8,
    "pdf.fonttype": 42,
    "axes.linewidth": 0.5,
    "xtick.major.width": 0.5,
    "xtick.major.size": 2,
    "ytick.major.size": 0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.left": False,
})

# (group_label, base_dir, model_a, lang_a, code_a, model_b, lang_b, code_b, corpora)
GROUPS = (
    ("4B (Gemma-3, IT base)", "gemma-3-4b-it", "mamaylm-4b", "ukr", "UK", "bggpt-4b", "bul", "BG", ("ntrex", "wmt24pp")),
    ("4B (Gemma-3, PT base)", "gemma-3-4b-pt", "mamaylm-4b", "ukr", "UK", "bggpt-4b", "bul", "BG", ("ntrex",)),
    ("9B (Gemma-2, IT base)", "gemma-2-9b-it", "mamaylm-9b", "ukr", "UK", "bggpt-9b", "bul", "BG", ("ntrex", "wmt24pp")),
    ("7B (Mistral-7B base)",  "mistral-7b",    "bielik-7b",  "pol", "PL", "leolm-7b", "deu", "DE", ("ntrex", "wmt24pp")),
)

SHORT = {
    "mamaylm-4b": "MamayLM-4B",
    "bggpt-4b": "BgGPT-4B",
    "mamaylm-9b": "MamayLM-9B",
    "bggpt-9b": "BgGPT-9B",
    "bielik-7b": "Bielik-7B",
    "leolm-7b": "LeoLM-7B",
}


def _find_model_dir(name: str) -> str:
    for root in ("cache/siblings_9b", "cache/support", "cache/b1"):
        rel = f"{root}/{name}.legacy32"
        if store.exists(f"{rel}/windows.csv"):
            return rel
    raise FileNotFoundError(f"Missing bundled cache directory for {name}")


def _load_u16(name: str, corpus: str) -> dict:
    rel = _find_model_dir(name)
    out = {}
    for r in store.read_csv_rows(f"{rel}/windows.csv"):
        if r["corpus"] == corpus and r["variant"] == "a" and not r["partner"] and r["scheme"] == "u16":
            out.setdefault(r["lang"], {})[int(r["window"])] = (float(r["n"]), float(r["kl"]))
    return {l: np.array([v[i] for i in range(32)], dtype=float) for l, v in out.items() if len(v) == 32}


def _ratio_stats(arr_m: np.ndarray, arr_b: np.ndarray, ix: np.ndarray):
    # arr shape (32, 2): [n, kl]
    kl_m = arr_m[ix, 1].sum(1) / arr_m[ix, 0].sum(1)
    kl_b = arr_b[ix, 1].sum(1) / arr_b[ix, 0].sum(1)
    ln_ratio = np.log(kl_m / kl_b)
    bits = ln_ratio / np.log(4.0)  # 0.5 * log2(KL_m / KL_b)
    return dict(
        bits=float(bits[0]),
        lo=float(np.percentile(bits[1:], 2.5)),
        hi=float(np.percentile(bits[1:], 97.5)),
        ln_kl=float(ln_ratio[0]),
        kl_ratio=float(kl_m[0] / kl_b[0]),
    )


def compute_rows(corpus: str) -> list[dict]:
    rng = np.random.default_rng(0)
    ix = np.vstack([np.arange(32), rng.integers(0, 32, (10000, 32))])
    rows = []
    for label, base, ma, la, ca, mb, lb, cb, corpora in GROUPS:
        if corpus not in corpora:
            continue
        sb = _load_u16(base, corpus)
        sa = _load_u16(ma, corpus)
        sz = _load_u16(mb, corpus)
        for taught_m, sib_m, lang, code, s_taught, s_sib in (
            (ma, mb, la, ca, sa, sz),
            (mb, ma, lb, cb, sz, sa),
        ):
            t_st = _ratio_stats(s_taught[lang], sb[lang], ix)
            s_st = _ratio_stats(s_sib[lang], sb[lang], ix)
            gap = s_st["bits"] - t_st["bits"]
            own_share = (-t_st["bits"] / gap) if gap > 0 else float("nan")
            rows.append(dict(
                group=label,
                base=base,
                corpus=corpus,
                lang=code,
                taught_model=taught_m,
                sibling_model=sib_m,
                taught_bits=t_st["bits"],
                taught_lo=t_st["lo"],
                taught_hi=t_st["hi"],
                sibling_bits=s_st["bits"],
                sibling_lo=s_st["lo"],
                sibling_hi=s_st["hi"],
                taught_ln_kl=t_st["ln_kl"],
                sibling_ln_kl=s_st["ln_kl"],
                taught_kl_ratio=t_st["kl_ratio"],
                sibling_kl_ratio=s_st["kl_ratio"],
                own_share_bits=own_share,
            ))
    return rows


def _render_one(rows: list[dict], corpus: str, out_dir: pathlib.Path, stem: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"{stem}.csv"
    cols = list(rows[0].keys())
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})

    # Group rows for spaced vertical layout with crisp group headers above each pair.
    groups = []
    seen = {}
    for r in rows:
        if r["group"] not in seen:
            seen[r["group"]] = []
            groups.append((r["group"], seen[r["group"]]))
        seen[r["group"]].append(r)

    y_pos = []
    headers = []
    cur = 0.0
    for gi, (glabel, grows) in enumerate(groups):
        if gi > 0:
            cur += 0.30
        headers.append((cur, glabel))
        cur += 0.56
        for r in grows:
            y_pos.append((cur, r))
            cur += 0.80
    total_h = cur

    fig_h = 0.52 + 0.252 * total_h if len(groups) == 4 else 0.50 + 0.252 * total_h
    fig, ax = plt.subplots(figsize=(3.15, fig_h))
    fig.subplots_adjust(
        left=0.23, right=0.97,
        top=0.90 if len(groups) == 4 else 0.88,
        bottom=0.145 if len(groups) == 4 else 0.18,
    )

    vals = [v for r in rows for v in (r["taught_lo"], r["taught_hi"], r["sibling_lo"], r["sibling_hi"])]
    xmin_data = float(np.floor((min(vals) - 0.10) / 0.4) * 0.4)
    xmax_data = float(np.ceil((max(vals) + 0.10) / 0.4) * 0.4)
    xmin = min(-0.8, xmin_data)
    xmax = max(1.2, xmax_data)

    off = 0.165
    bar_h = 0.26
    for y, r in y_pos:
        tb, sb = r["taught_bits"], r["sibling_bits"]
        ax.barh(y - off, tb, bar_h, color=DARK_BAR, ec=INK, lw=0.45, zorder=2)
        ax.barh(y + off, sb, bar_h, color="white", ec=INK, lw=0.45, hatch="//////", zorder=2)
        ax.plot([r["taught_lo"], r["taught_hi"]], [y - off, y - off], color=INK, lw=0.75, zorder=3)
        ax.plot([r["sibling_lo"], r["sibling_hi"]], [y + off, y + off], color=INK, lw=0.75, zorder=3)
        ax.plot(tb, y - off, "o", ms=2.6, mfc=INK, mec=INK, mew=0.4, zorder=4)
        ax.plot(sb, y + off, "D", ms=2.6, mfc="white", mec=INK, mew=0.55, zorder=4)
        # Compact value annotations (Unicode minus); when both bars lie left of 0, place sibling label right of 0.
        t_txt = f"{tb:+.2f}".replace("-", "\u2212")
        ax.text(r["taught_hi"] + 0.03 if tb >= 0 else r["taught_lo"] - 0.03, y - off, t_txt,
                va="center", ha="left" if tb >= 0 else "right", fontsize=5.2, color=INK)
        s_txt = f"{sb:+.2f}".replace("-", "\u2212")
        if tb < 0 and sb < 0:
            ax.text(0.04, y + off, s_txt, va="center", ha="left", fontsize=5.2, color=INK)
        else:
            ax.text(r["sibling_hi"] + 0.03 if sb >= 0 else r["sibling_lo"] - 0.03, y + off, s_txt,
                    va="center", ha="left" if sb >= 0 else "right", fontsize=5.2, color=INK)

    for gi, (hy, glabel) in enumerate(headers):
        if gi > 0:
            ax.axhline(hy - 0.19, color="#aaaaaa", lw=0.45, ls="--", zorder=1)
        ax.text(xmin - 0.14, hy + 0.06, glabel, va="center", ha="left", fontsize=5.8, fontweight="bold", color=INK)

    ax.axvline(0.0, color=INK, lw=0.75, zorder=3)
    ax.set_yticks([y for y, _ in y_pos])
    ax.set_yticklabels([f"{r['lang']} ({SHORT[r['taught_model']].split('-')[0]})" for _, r in y_pos], fontsize=5.8)
    ax.set_ylim(total_h - 0.24, -0.22)
    ax.set_xlim(xmin - 0.20, xmax + 0.14)
    ticks = np.arange(xmin, xmax + 0.01, 0.4)
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t:+.1f}".replace("-", "\u2212") if abs(t) > 1e-6 else "0" for t in ticks], fontsize=5.8)
    ax.grid(axis="x", color=GRID, lw=0.4, zorder=0)
    ax.set_axisbelow(True)

    ax.set_xlabel(r"$\frac{1}{2}\log_2(\mathrm{KL}/\mathrm{KL}_{\mathrm{base}})$ at 16 levels (bits; 0 = base)", fontsize=6.2, labelpad=2.5)
    legend_handles = [
        plt.Rectangle((0, 0), 1, 1, fc=DARK_BAR, ec=INK, lw=0.45),
        plt.Rectangle((0, 0), 1, 1, fc="white", ec=INK, lw=0.45, hatch="//////"),
    ]
    fig.legend(
        legend_handles,
        ["taught model (own lang.)", "sibling (other lang.)"],
        loc="upper center",
        bbox_to_anchor=(0.55, 0.985),
        ncol=2,
        frameon=False,
        fontsize=6.0,
        handletextpad=0.4,
        columnspacing=1.0,
        borderpad=0.1,
    )

    pdf_path = out_dir / f"{stem}.pdf"
    png_path = out_dir / f"{stem}.png"
    fig.savefig(pdf_path, metadata={"Creator": None, "Producer": None, "Author": None, "Title": None, "Subject": None, "CreationDate": None})
    fig.savefig(png_path, dpi=220, metadata={"Software": None, "Author": None, "Title": None, "Description": None, "Source": None})
    plt.close(fig)
    return pdf_path, png_path, csv_path


def render_all(fig_dir: pathlib.Path, derived_dir: pathlib.Path | None = None) -> list[tuple[pathlib.Path, pathlib.Path, pathlib.Path]]:
    outputs = []
    for corpus in ("ntrex", "wmt24pp"):
        rows = compute_rows(corpus)
        stem = f"fig_who_pays_{corpus}"
        pdf_p, png_p, csv_p = _render_one(rows, corpus, fig_dir, stem)
        if derived_dir is not None and derived_dir != fig_dir:
            derived_dir.mkdir(parents=True, exist_ok=True)
            dst_csv = derived_dir / f"{stem}.csv"
            dst_csv.write_bytes(csv_p.read_bytes())
            csv_p.unlink()
            csv_p = dst_csv
        outputs.append((pdf_p, png_p, csv_p))
    return outputs


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", type=pathlib.Path, help="Optional override for bundled data/ directory")
    ap.add_argument("--out", type=pathlib.Path, required=True, help="Output directory for PDF, PNG, and CSV")
    a = ap.parse_args()
    if a.data_root is not None:
        store.DATA_ROOT = a.data_root.resolve()
    outs = render_all(a.out, derived_dir=a.out)
    for pdf_p, png_p, csv_p in outs:
        print(f"Wrote {pdf_p.name} ({pdf_p.stat().st_size} B), {png_p.name} ({png_p.stat().st_size} B), {csv_p.name} ({csv_p.stat().st_size} B)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
