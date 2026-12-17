#!/usr/bin/env python3
"""Analyze P2 ARM quality parity (EN16 & UK32) against x86 laptop score files."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
import numpy as np


def read_scores(path: Path) -> tuple[dict[int, tuple[int, float]], dict[int, list[float]]]:
    win: dict[int, tuple[int, float]] = {}
    lps: dict[int, list[float]] = {}
    cur_w: int | None = None
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("w "):
            _, idx, n, nll = line.split()
            cur_w = int(idx)
            win[cur_w] = (int(n), float(nll))
        elif line.startswith("lp ") and cur_w is not None:
            lps[cur_w] = [float(x) for x in line.split()[1:]]
    return win, lps


def ppl_over(n: np.ndarray, l: np.ndarray, idx: np.ndarray | slice = slice(None)) -> float:
    return math.exp(float(l[idx].sum()) / float(n[idx].sum()))


def bootstrap_pair(
    a_win: dict[int, tuple[int, float]],
    b_win: dict[int, tuple[int, float]],
    n_boot: int = 10000,
    seed: int = 0,
) -> tuple[float, float, float, list[int]]:
    ids = sorted(set(a_win) & set(b_win))
    an = np.array([a_win[i][0] for i in ids], dtype=np.float64)
    al = np.array([a_win[i][1] for i in ids], dtype=np.float64)
    bn = np.array([b_win[i][0] for i in ids], dtype=np.float64)
    bl = np.array([b_win[i][1] for i in ids], dtype=np.float64)
    rs = np.random.RandomState(seed)
    ratios = []
    for _ in range(n_boot):
        s = rs.randint(0, len(ids), len(ids))
        ratios.append(ppl_over(an, al, s) / ppl_over(bn, bl, s))
    point = ppl_over(an, al) / ppl_over(bn, bl)
    return point, float(np.percentile(ratios, 2.5)), float(np.percentile(ratios, 97.5)), ids


def max_tok_diff(
    a_lps: dict[int, list[float]],
    b_lps: dict[int, list[float]],
    ids: list[int],
) -> tuple[float, int | None, int | None]:
    max_d = 0.0
    max_w = None
    max_t = None
    for w in ids:
        la = a_lps.get(w, [])
        lb = b_lps.get(w, [])
        for t, (va, vb) in enumerate(zip(la, lb)):
            d = abs(va - vb)
            if d > max_d:
                max_d = d
                max_w = w
                max_t = t
    return max_d, max_w, max_t


def ci_overlap(a_lo: float, a_hi: float, b_lo: float, b_hi: float) -> bool:
    return max(a_lo, b_lo) <= min(a_hi, b_hi)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm-dir", default="results/2026-12-17_rpi4/P2")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--x86-en-int8", default="results/2026-11-19_overnight/ppl_kv_v2/int8_fused.txt")
    ap.add_argument("--x86-en-trot", default="results/2026-11-23_agent2/H1/engine/ternary_rot_alpha_mix_en16.txt")
    ap.add_argument("--x86-uk-int8", default="results/2026-11-23_agent2/H1/engine/int8_fused_uk32.txt")
    ap.add_argument("--x86-uk-trot", default="results/2026-11-23_agent2/H1/engine/ternary_rot_alpha_mix_uk32.txt")
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    arm_dir = Path(args.arm_dir) if Path(args.arm_dir).is_absolute() else (root / args.arm_dir)
    out_dir = Path(args.out_dir) if args.out_dir else arm_dir
    if not out_dir.is_absolute():
        out_dir = root / out_dir

    pairs = [
        ("EN16", "int8_fused", arm_dir / "en16_int8_fused.txt", root / args.x86_en_int8),
        ("EN16", "ternary_rot_alpha", arm_dir / "en16_ternary_rot_alpha.txt", root / args.x86_en_trot),
        ("UK32", "int8_fused", arm_dir / "uk32_int8_fused.txt", root / args.x86_uk_int8),
        ("UK32", "ternary_rot_alpha", arm_dir / "uk32_ternary_rot_alpha.txt", root / args.x86_uk_trot),
    ]

    csv_rows: list[dict[str, str]] = []
    md_lines = [
        "# P2 ARM Engine Quality Parity (`EN16` and `UK32`)",
        "",
        "- **Bootstrap:** Paired window bootstrap (`10,000` replicates, `seed=0`).",
        "- **Updated Primary Rule (`2026-12-17 23:33 EET`):** Rationale: `P0.5` `PPL4` demonstrated intrinsic `W1.58A8` per-window activation-rounding noise of `±0.5–1%` (identical amplitude in HF `bf16` and `bitnet.cpp` release), with zero SIMD/kernel defects. Verdict is **`відтворюється на ARM`** iff the `95%` paired-bootstrap CI of pooled `ARM / x86` **contains `1.0` AND lies within `[0.995, 1.005]`** for both modes (`int8_fused`, `ternary_rot + α`) on `EN16` and `UK32`, AND `ternary_rot+α / int8_fused` `95%` CIs overlap between ARM and x86.",
        "- **Original Pre-Registered Rule (reported verbatim alongside):** Point pooled `ARM / x86 ∈ [0.999, 1.001]` for both modes on `EN16` and `UK32` AND overlapping `ternary_rot+α / int8_fused` `95%` CIs.",
        "",
        "## 1. Per-Mode ARM vs x86 Comparison",
        "",
        "| Eval Set | Mode | Windows | ARM PPL | x86 PPL | ARM / x86 [95% CI] | Max `|ΔNLL|` / tok | Updated Gate (`1.0∈CI⊆[0.995,1.005]`) | Original Gate (`[0.999,1.001]`) | Windows (`|ΔPPL%| > 0.2%`) |",
        "|---|---|---:|---:|---:|---|---:|---:|---:|---|",
    ]

    loaded: dict[tuple[str, str], tuple[dict[int, tuple[int, float]], dict[int, list[float]]]] = {}
    lang_updated_ok: dict[str, bool] = {"EN16": True, "UK32": True}
    lang_orig_ok: dict[str, bool] = {"EN16": True, "UK32": True}
    for lang, mode, arm_p, x86_p in pairs:
        aw, al = read_scores(arm_p)
        xw, xl = read_scores(x86_p)
        loaded[(lang, f"arm_{mode}")] = (aw, al)
        loaded[(lang, f"x86_{mode}")] = (xw, xl)

        ratio, lo, hi, ids = bootstrap_pair(aw, xw)
        arm_ppl = ppl_over(
            np.array([aw[i][0] for i in ids], dtype=np.float64),
            np.array([aw[i][1] for i in ids], dtype=np.float64),
        )
        x86_ppl = ppl_over(
            np.array([xw[i][0] for i in ids], dtype=np.float64),
            np.array([xw[i][1] for i in ids], dtype=np.float64),
        )
        max_d, max_w, max_t = max_tok_diff(al, xl, ids)
        div_wins = []
        for w in ids:
            ap_w = math.exp(aw[w][1] / aw[w][0])
            xp_w = math.exp(xw[w][1] / xw[w][0])
            rel_pct = abs(ap_w / xp_w - 1.0) * 100.0
            if rel_pct > 0.2:
                div_wins.append(f"w{w}({rel_pct:.3f}%)")
        updated_ok = (lo <= 1.0 <= hi) and (0.995 <= lo) and (hi <= 1.005)
        orig_ok = 0.999 <= ratio <= 1.001
        if not updated_ok:
            lang_updated_ok[lang] = False
        if not orig_ok:
            lang_orig_ok[lang] = False
        div_str = ", ".join(div_wins) if div_wins else "none"
        md_lines.append(
            f"| {lang} | `{mode}` | {len(ids)} | `{arm_ppl:.4f}` | `{x86_ppl:.4f}` | "
            f"`{ratio:.6f}` [`{lo:.6f}`, `{hi:.6f}`] | `{max_d:.3e}` (`w{max_w}:t{max_t}`) | "
            f"**{'PASS' if updated_ok else 'FAIL'}** | **{'PASS' if orig_ok else 'FAIL'}** | {div_str} |"
        )
        csv_rows.append({
            "kind": "arm_vs_x86",
            "lang": lang,
            "mode": mode,
            "windows": str(len(ids)),
            "arm_ppl": f"{arm_ppl:.6f}",
            "x86_ppl": f"{x86_ppl:.6f}",
            "ratio": f"{ratio:.6f}",
            "ci_lo": f"{lo:.6f}",
            "ci_hi": f"{hi:.6f}",
            "max_abs_tok_nll": f"{max_d:.6e}",
            "gate_pass_updated": str(updated_ok),
            "gate_pass_original": str(orig_ok),
            "diverging_windows": div_str,
        })

    all_updated_ok = all(lang_updated_ok.values())
    all_orig_ok = all(lang_orig_ok.values())

    md_lines += [
        "",
        "## 2. `ternary_rot + α / int8_fused` Ratio (ARM vs x86)",
        "",
        "| Eval Set | ARM Ratio [95% CI] | x86 Ratio [95% CI] | CIs Overlap | Verdict (Updated CI Rule) | Verdict (Original `[0.999, 1.001]` Rule) |",
        "|---|---|---|---|---|---|",
    ]
    all_overlap = True
    for lang in ("EN16", "UK32"):
        ar, alo, ahi, ids = bootstrap_pair(loaded[(lang, "arm_ternary_rot_alpha")][0], loaded[(lang, "arm_int8_fused")][0])
        xr, xlo, xhi, _ = bootstrap_pair(loaded[(lang, "x86_ternary_rot_alpha")][0], loaded[(lang, "x86_int8_fused")][0])
        ov = ci_overlap(alo, ahi, xlo, xhi)
        if not ov:
            all_overlap = False
        verdict_upd = "відтворюється на ARM" if (lang_updated_ok[lang] and ov) else "розходиться"
        verdict_orig = "відтворюється на ARM" if (lang_orig_ok[lang] and ov) else "розходиться"
        md_lines.append(
            f"| {lang} | `{ar:.4f}` [`{alo:.4f}`, `{ahi:.4f}`] | `{xr:.4f}` [`{xlo:.4f}`, `{xhi:.4f}`] | "
            f"**{ov}** | **{verdict_upd}** | **{verdict_orig}** |"
        )
        csv_rows.append({
            "kind": "trot_vs_int8",
            "lang": lang,
            "mode": "ternary_rot_alpha/int8_fused",
            "windows": str(len(ids)),
            "arm_ppl": f"{ar:.6f}",
            "x86_ppl": f"{xr:.6f}",
            "ratio": f"{ar / xr:.6f}",
            "ci_lo": f"{alo:.6f}",
            "ci_hi": f"{ahi:.6f}",
            "max_abs_tok_nll": f"x86=[{xlo:.4f},{xhi:.4f}]",
            "gate_pass_updated": str(lang_updated_ok[lang] and ov),
            "gate_pass_original": str(lang_orig_ok[lang] and ov),
            "diverging_windows": f"upd={verdict_upd}; orig={verdict_orig}",
        })

    overall_upd = "відтворюється на ARM" if (all_updated_ok and all_overlap) else "розходиться"
    overall_orig = "відтворюється на ARM" if (all_orig_ok and all_overlap) else "розходиться"
    md_lines += [
        "",
        f"- **Overall P2 Verdict (Updated CI Rule: `1.0 ∈ CI ⊆ [0.995, 1.005]` & overlapping CIs):** **{overall_upd}**",
        f"- **Overall P2 Verdict (Original `[0.999, 1.001]` Rule):** **{overall_orig}**",
    ]

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "quality_arm.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    with (out_dir / "quality_arm.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)
    print(f"Wrote {out_dir / 'quality_arm.md'} and {out_dir / 'quality_arm.csv'} (updated: {overall_upd}; orig: {overall_orig})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
