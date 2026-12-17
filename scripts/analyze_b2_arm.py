#!/usr/bin/env python3
"""Analyze B2-ARM bytes-per-token hypothesis, STREAM bandwidth, and thread scaling."""

from __future__ import annotations

import argparse
import csv
import math
import statistics
from pathlib import Path


def read_stream_csv(path: Path) -> dict[tuple[str, int], dict[str, float]]:
    out: dict[tuple[str, int], dict[str, float]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split(",")
        if parts[0] == "stream_summary":
            kernel, thr = parts[1], int(parts[2])
            out[(kernel, thr)] = {
                "median": float(parts[3]),
                "iqr": float(parts[4]),
                "min": float(parts[5]),
                "max": float(parts[6]),
            }
    return out


def classify_engine(implied_bw: float, triad_4t: float, ratio_4_over_2: float, ratio_4_over_1: float) -> str:
    if implied_bw >= 0.65 * triad_4t and ratio_4_over_2 < 1.35:
        return "memory-bound"
    if implied_bw < 0.35 * triad_4t and (ratio_4_over_2 >= 1.65 or ratio_4_over_1 >= 3.0):
        return "compute-bound"
    return "mixed"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--b2-dir", default="results/2026-12-17_rpi4/B2")
    ap.add_argument("--tenzo-gb", type=float, default=0.8516)
    ap.add_argument("--bitnet-gb", type=float, default=1.1794)
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    b2_dir = Path(args.b2_dir) if Path(args.b2_dir).is_absolute() else (root / args.b2_dir)
    stream = read_stream_csv(b2_dir / "stream_lite.csv")
    triad_4t = stream[("triad", 4)]["median"]
    copy_4t = stream[("copy", 4)]["median"]

    with (b2_dir / "decode_scaling.csv").open("r", encoding="utf-8", newline="") as f:
        dec_rows = list(csv.DictReader(f))

    engines = []
    for eng in ("tenzo", "bitnet.cpp"):
        if any(r["engine"] == eng and r.get("tg_tps") for r in dec_rows):
            engines.append(eng)

    md = [
        "# B2-ARM: Memory Bandwidth & Bytes-per-Token Attribution on Raspberry Pi 4B",
        "",
        "## 1. STREAM-Lite Memory Bandwidth (`3 × 128 MiB` arrays, `n=10` reps)",
        "",
        "| Kernel | Threads | Median (GB/s) | IQR (GB/s) | Min–Max (GB/s) |",
        "|---|---:|---:|---:|---:|",
    ]
    for kernel in ("copy", "triad"):
        for thr in (1, 4):
            s = stream[(kernel, thr)]
            md.append(f"| `{kernel}` | {thr} | `{s['median']:.3f}` | `{s['iqr']:.3f}` | `{s['min']:.3f}–{s['max']:.3f}` |")

    md += [
        "",
        "## 2. Decode Thread Scaling (`pp=16, tg=64, n=3`) & Implied Bandwidth",
        "",
        f"- Bytes streamed per decoded token (computed from model files): Tenzo `int8_fused` = **`{args.tenzo_gb:.4f} GB/tok`**, `bitnet.cpp` (`i2_s`) = **`{args.bitnet_gb:.4f} GB/tok`** (`{args.bitnet_gb / args.tenzo_gb:.3f}×` ratio).",
        "",
        "| Engine | KV | 1T `tg_tps` med | 2T `tg_tps` med | 4T `tg_tps` med | `4T / 1T` | `4T / 2T` | Implied BW @ 4T (GB/s) | Implied / Triad 4T | Verdict |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]

    summary_csv_rows = []
    med_4t = {}
    for eng in engines:
        bytes_gb = args.tenzo_gb if eng == "tenzo" else args.bitnet_gb
        kv_label = sorted({r["kv"] for r in dec_rows if r["engine"] == eng and r.get("tg_tps")})[0]
        meds = {}
        for thr in (1, 2, 4):
            vals = [float(r["tg_tps"]) for r in dec_rows if r["engine"] == eng and int(r["threads"]) == thr and r.get("tg_tps")]
            meds[thr] = statistics.median(vals)
        r41 = meds[4] / meds[1]
        r42 = meds[4] / meds[2]
        ibw = meds[4] * bytes_gb
        frac_triad = ibw / triad_4t
        verdict = classify_engine(ibw, triad_4t, r42, r41)
        med_4t[eng] = (meds[4], ibw, verdict, r41, r42)
        md.append(
            f"| `{eng}` | `{kv_label}` | `{meds[1]:.2f}` | `{meds[2]:.2f}` | `{meds[4]:.2f}` | "
            f"`{r41:.2f}×` | `{r42:.2f}×` | `{ibw:.2f}` | `{frac_triad:.2f}×` | **`{verdict}`** |"
        )
        summary_csv_rows.append({
            "engine": eng,
            "kv": kv_label,
            "bytes_per_tok_gb": f"{bytes_gb:.4f}",
            "tg_1t": f"{meds[1]:.4f}",
            "tg_2t": f"{meds[2]:.4f}",
            "tg_4t": f"{meds[4]:.4f}",
            "scale_4_1": f"{r41:.4f}",
            "scale_4_2": f"{r42:.4f}",
            "implied_bw_gbps": f"{ibw:.4f}",
            "triad_4t_gbps": f"{triad_4t:.4f}",
            "copy_4t_gbps": f"{copy_4t:.4f}",
            "frac_triad": f"{frac_triad:.4f}",
            "verdict": verdict,
        })

    if "tenzo" in med_4t and "bitnet.cpp" in med_4t:
        obs_ratio = med_4t["tenzo"][0] / med_4t["bitnet.cpp"][0]
        pred_ratio = args.bitnet_gb / args.tenzo_gb
        md += [
            "",
            "## 3. Bytes-per-Token Prediction Check",
            "",
            f"- Predicted `tg(Tenzo) / tg(bitnet.cpp)` if both memory-bound: **`{pred_ratio:.3f}×`** (`{args.bitnet_gb:.4f} / {args.tenzo_gb:.4f}`).",
            f"- Observed `tg(Tenzo) / tg(bitnet.cpp)` at 4T (`pp=16, tg=64`): **`{obs_ratio:.3f}×`** (`{med_4t['tenzo'][0]:.2f} / {med_4t['bitnet.cpp'][0]:.2f} tok/s`).",
        ]

    (b2_dir / "bandwidth.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    with (b2_dir / "bandwidth_summary.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_csv_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_csv_rows)
    print(f"Wrote {b2_dir / 'bandwidth.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
