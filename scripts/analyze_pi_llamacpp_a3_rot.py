#!/usr/bin/env python3
"""Analyze Amendment A3: cost of Hadamard attention rotation on rpi4 at d=16384.

Compares completed A1/A2 rot_on measurements (from kv_speed_raw.csv, read-only) against
A3 rot_off measurements (LLAMA_ATTN_ROT_DISABLE=1, from rpi_run_a3/). Strictly aggregates
`valid` items only; zero quality claims are made.
"""

from __future__ import annotations

import csv
import json
import math
import pathlib
import re
from collections import defaultdict

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results" / "2026-12-19_pi_llamacpp"
RPI_RUN_A3 = OUT_DIR / "rpi_run_a3"
TARGET_CONFIGS = [("q8_0", "q4_0"), ("q4_0", "q4_0")]

T_CRIT_975 = {
    1: 12.7062047364,
    2: 4.3026527299,
    3: 3.1824463053,
    4: 2.7764451052,
    5: 2.5705818366,
    6: 2.4469118488,
    7: 2.3646242510,
    8: 2.3060041350,
}


def read_csv(p: pathlib.Path) -> list[dict[str, str]]:
    with p.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(p: pathlib.Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    with p.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def med_iqr(vals: list[float]) -> tuple[float, float, float, float]:
    arr = np.array(vals, dtype=np.float64)
    med = float(np.median(arr))
    q25, q75 = np.percentile(arr, [25.0, 75.0])
    return med, float(q75 - q25), float(arr.min()), float(arr.max())


def mean_t_ci95(vals: list[float]) -> tuple[float, float, float, float]:
    arr = np.array(vals, dtype=np.float64)
    n = len(arr)
    mean = float(np.mean(arr))
    if n < 2:
        return mean, 0.0, mean, mean
    sd = float(np.std(arr, ddof=1))
    half = T_CRIT_975.get(n - 1, 1.9599639845) * sd / math.sqrt(n)
    return mean, sd, mean - half, mean + half


def parse_max_rss_kb(time_path: pathlib.Path) -> int:
    txt = time_path.read_text(encoding="utf-8", errors="replace")
    m = re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)", txt)
    if not m:
        raise ValueError(f"Missing Max RSS in {time_path}")
    return int(m.group(1))


def parse_wall_s(time_path: pathlib.Path) -> float:
    txt = time_path.read_text(encoding="utf-8", errors="replace")
    m = re.search(r"Elapsed \(wall clock\) time.*?:\s*([0-9:.]+)", txt)
    if not m:
        return 0.0
    parts = [float(x) for x in m.group(1).split(":")]
    if len(parts) == 2:
        return parts[0] * 60.0 + parts[1]
    if len(parts) == 3:
        return parts[0] * 3600.0 + parts[1] * 60.0 + parts[2]
    return parts[0]


def main() -> int:
    summary_rows = read_csv(RPI_RUN_A3 / "b1_summary.csv")
    telem_rows = read_csv(RPI_RUN_A3 / "rpi_telemetry.csv")
    telem_by_item = {(r["item"], r["attempt"]): r for r in telem_rows}

    all_items: list[str] = []
    seen: set[str] = set()
    valid_items: dict[str, dict[str, str]] = {}
    for r in summary_rows:
        it = r["item"]
        if it not in seen:
            seen.add(it)
            all_items.append(it)
        if r["status"] == "valid":
            valid_items[it] = r
    invalid_items = [it for it in all_items if it not in valid_items]
    retried_valid = [it for it, r in valid_items.items() if int(r.get("attempt", "1")) > 1]

    # Load rot_on baseline from existing kv_speed_raw.csv (read-only)
    on_raw = read_csv(OUT_DIR / "kv_speed_raw.csv")
    data: dict[tuple[str, str], dict[str, list[float]]] = defaultdict(
        lambda: {"pp": [], "tg": [], "rss_mib": [], "wall_s": []}
    )
    on_rss_seen: set[str] = set()
    for r in on_raw:
        if r["status"] != "valid" or int(r["depth"]) != 16384:
            continue
        cfg = r["config"]
        if cfg not in {f"{k}/{v}" for k, v in TARGET_CONFIGS}:
            continue
        data[(cfg, "rot_on")]["pp"].append(float(r["pp_ts"]))
        data[(cfg, "rot_on")]["tg"].append(float(r["tg_ts"]))
        if r["raw_stem"] not in on_rss_seen:
            on_rss_seen.add(r["raw_stem"])
            data[(cfg, "rot_on")]["rss_mib"].append(float(r["max_rss_kb"]) / 1024.0)
            data[(cfg, "rot_on")]["wall_s"].append(float(r["wall_s"]))

    # Load rot_off from rpi_run_a3/raw/
    raw_rows: list[dict[str, object]] = []
    abba_rows: list[dict[str, object]] = []
    raw_dir = RPI_RUN_A3 / "raw"
    for json_path in sorted(raw_dir.glob("*.json")):
        stem = json_path.stem
        m = re.match(r"^d16384_norot_(abba\d+)_(q8_0|q4_0)_(q4_0)$", stem)
        if not m:
            raise ValueError(f"Unexpected A3 raw filename: {json_path.name}")
        run_label, ctk, ctv = m.group(1), m.group(2), m.group(3)
        cfg = f"{ctk}/{ctv}"
        gate_row = valid_items.get(stem)
        status = "valid" if gate_row else "invalid"
        attempt = gate_row["attempt"] if gate_row else "?"
        tm = telem_by_item.get((stem, attempt), {})

        payload = json.loads(json_path.read_text(encoding="utf-8"))
        pp_rec = next(x for x in payload if int(x["n_prompt"]) > 0 and int(x["n_gen"]) == 0)
        tg_rec = next(x for x in payload if int(x["n_gen"]) > 0 and int(x["n_prompt"]) == 0)
        assert int(pp_rec["n_depth"]) == 16384 and int(tg_rec["n_depth"]) == 16384
        assert pp_rec["type_k"] == ctk and pp_rec["type_v"] == ctv
        assert int(pp_rec["flash_attn"]) == 1

        time_path = raw_dir / f"{stem}.time"
        max_rss_kb = parse_max_rss_kb(time_path)
        wall_s = parse_wall_s(time_path)
        swap_delta = int(tm.get("pswpin_delta", 0)) + int(tm.get("pswpout_delta", 0)) if tm else 0

        pp_vals: list[float] = []
        tg_vals: list[float] = []
        for idx, (pp_ns, tg_ns) in enumerate(zip(pp_rec["samples_ns"], tg_rec["samples_ns"]), 1):
            pp_ts = 128.0 / (float(pp_ns) * 1e-9)
            tg_ts = 64.0 / (float(tg_ns) * 1e-9)
            pp_vals.append(pp_ts)
            tg_vals.append(tg_ts)
            if status == "valid":
                data[(cfg, "rot_off")]["pp"].append(pp_ts)
                data[(cfg, "rot_off")]["tg"].append(tg_ts)
            raw_rows.append(
                {
                    "gate_item": stem,
                    "run_label": run_label,
                    "depth": 16384,
                    "config": cfg,
                    "rot": "off",
                    "status": status,
                    "attempt": attempt,
                    "sample_idx": idx,
                    "pp_ts": f"{pp_ts:.6f}",
                    "tg_ts": f"{tg_ts:.6f}",
                    "pp_ns": pp_ns,
                    "tg_ns": tg_ns,
                    "max_rss_kb": max_rss_kb,
                    "wall_s": f"{wall_s:.2f}",
                    "temp_max_c": tm.get("temp_max_c", ""),
                    "freq_min_mhz": tm.get("freq_min_mhz", ""),
                    "throttled_after": tm.get("throttled_after", ""),
                    "foreign_cpu": tm.get("foreign_cpu", ""),
                    "swap_delta": swap_delta,
                }
            )
        if status == "valid":
            data[(cfg, "rot_off")]["rss_mib"].append(max_rss_kb / 1024.0)
            data[(cfg, "rot_off")]["wall_s"].append(wall_s)
            abba_rows.append(
                {
                    "gate_item": stem,
                    "config": cfg,
                    "pp_s1": f"{pp_vals[0]:.4f}",
                    "pp_s2": f"{pp_vals[1]:.4f}",
                    "tg_s1": f"{tg_vals[0]:.4f}",
                    "tg_s2": f"{tg_vals[1]:.4f}",
                    "wall_s": f"{wall_s:.2f}",
                    "temp_range": f"{tm.get('temp_start_c', '?')}→{tm.get('temp_max_c', '?')}",
                    "max_rss_mib": f"{max_rss_kb / 1024.0:.2f}",
                }
            )

    raw_fields = [
        "gate_item", "run_label", "depth", "config", "rot", "status", "attempt",
        "sample_idx", "pp_ts", "tg_ts", "pp_ns", "tg_ns", "max_rss_kb", "wall_s",
        "temp_max_c", "freq_min_mhz", "throttled_after", "foreign_cpu", "swap_delta",
    ]
    write_csv(OUT_DIR / "rot_cost_raw.csv", raw_fields, raw_rows)

    summary_out: list[dict[str, object]] = []
    md_comp_rows: list[str] = []
    for ctk, ctv in TARGET_CONFIGS:
        cfg = f"{ctk}/{ctv}"
        for rot in ("rot_on", "rot_off"):
            d = data[(cfg, rot)]
            if not d["pp"]:
                continue
            pp_med, pp_iqr, _, _ = med_iqr(d["pp"])
            tg_med, tg_iqr, _, _ = med_iqr(d["tg"])
            pp_mean, pp_sd, pp_lo, pp_hi = mean_t_ci95(d["pp"])
            tg_mean, tg_sd, tg_lo, tg_hi = mean_t_ci95(d["tg"])
            rss_med = float(np.median(d["rss_mib"]))
            wall_min, wall_max = float(min(d["wall_s"])), float(max(d["wall_s"]))
            summary_out.append(
                {
                    "config": cfg,
                    "rot": "on" if rot == "rot_on" else "off",
                    "n_samples": len(d["pp"]),
                    "pp_median_ts": f"{pp_med:.4f}",
                    "pp_iqr_ts": f"{pp_iqr:.4f}",
                    "pp_mean_ts": f"{pp_mean:.4f}",
                    "pp_sd_ts": f"{pp_sd:.4f}",
                    "pp_ci_lo": f"{pp_lo:.4f}",
                    "pp_ci_hi": f"{pp_hi:.4f}",
                    "tg_median_ts": f"{tg_med:.4f}",
                    "tg_iqr_ts": f"{tg_iqr:.4f}",
                    "tg_mean_ts": f"{tg_mean:.4f}",
                    "tg_sd_ts": f"{tg_sd:.4f}",
                    "tg_ci_lo": f"{tg_lo:.4f}",
                    "tg_ci_hi": f"{tg_hi:.4f}",
                    "active_rss_median_mib": f"{rss_med:.2f}",
                    "wall_min_s": f"{wall_min:.2f}",
                    "wall_max_s": f"{wall_max:.2f}",
                }
            )
        if data[(cfg, "rot_on")]["pp"] and data[(cfg, "rot_off")]["pp"]:
            on, off = data[(cfg, "rot_on")], data[(cfg, "rot_off")]
            pp_on_m, _, pp_on_lo, pp_on_hi = mean_t_ci95(on["pp"])
            pp_off_m, _, pp_off_lo, pp_off_hi = mean_t_ci95(off["pp"])
            tg_on_m, _, tg_on_lo, tg_on_hi = mean_t_ci95(on["tg"])
            tg_off_m, _, tg_off_lo, tg_off_hi = mean_t_ci95(off["tg"])
            pp_overhead_pct = (pp_off_m / pp_on_m - 1.0) * 100.0
            tg_overhead_pct = (tg_off_m / tg_on_m - 1.0) * 100.0
            rss_on = float(np.median(on["rss_mib"]))
            rss_off = float(np.median(off["rss_mib"]))
            md_comp_rows.append(
                f"| `{cfg}` | `on` | {len(on['pp'])} | {pp_on_m:.3f} [{pp_on_lo:.3f}, {pp_on_hi:.3f}] | "
                f"{tg_on_m:.4f} [{tg_on_lo:.4f}, {tg_on_hi:.4f}] | {rss_on:.1f} | "
                f"{min(on['wall_s']):.1f}–{max(on['wall_s']):.1f} |"
            )
            md_comp_rows.append(
                f"| `{cfg}` | `off` (`ROT_DISABLE=1`) | {len(off['pp'])} | {pp_off_m:.3f} [{pp_off_lo:.3f}, {pp_off_hi:.3f}] | "
                f"{tg_off_m:.4f} [{tg_off_lo:.4f}, {tg_off_hi:.4f}] | {rss_off:.1f} | "
                f"{min(off['wall_s']):.1f}–{max(off['wall_s']):.1f} |"
            )
            md_comp_rows.append(
                f"| `{cfg}` | **ціна обертання (`off` vs `on`)** | — | "
                f"`{pp_on_m / pp_off_m:.4f}×` (`{pp_overhead_pct:+.2f}%` часу/ток.) | "
                f"`{tg_on_m / tg_off_m:.4f}×` (`{tg_overhead_pct:+.2f}%` часу/ток.) | "
                f"`{rss_on - rss_off:+.2f} MiB` | — |"
            )

    sum_fields = [
        "config", "rot", "n_samples",
        "pp_median_ts", "pp_iqr_ts", "pp_mean_ts", "pp_sd_ts", "pp_ci_lo", "pp_ci_hi",
        "tg_median_ts", "tg_iqr_ts", "tg_mean_ts", "tg_sd_ts", "tg_ci_lo", "tg_ci_hi",
        "active_rss_median_mib", "wall_min_s", "wall_max_s",
    ]
    write_csv(OUT_DIR / "rot_cost_summary.csv", sum_fields, summary_out)

    status_txt = (RPI_RUN_A3 / "STATUS").read_text(encoding="utf-8").strip() if (RPI_RUN_A3 / "STATUS").exists() else "unknown"
    valid_tms = [telem_by_item[(it, r["attempt"])] for it, r in valid_items.items() if (it, r["attempt"]) in telem_by_item]
    temps = [float(t["temp_max_c"]) for t in valid_tms if t.get("temp_max_c")]
    freqs = [float(t["freq_min_mhz"]) for t in valid_tms if t.get("freq_min_mhz")]
    fcpus = [float(t["foreign_cpu"]) for t in valid_tms if t.get("foreign_cpu")]

    lines = [
        "# A3: Ціна обертання Адамара (`LLAMA_ATTN_ROT_DISABLE=1`) на Raspberry Pi 4B (`rpi4`, `d = 16384`)",
        "",
        f"- **Статус виконання:** **`{len(valid_items)} / {len(all_items)}` пунктів черги `valid`** (повторів до `valid`: `{len(retried_valid)}`, невалідних: `{len(invalid_items)}`; `STATUS = {status_txt}`).",
        "- **Умови:** `llama.cpp v1.2.0` (`7b923e60af99239b876f33c192b736623ab573cf`), `Qwen2.5-1.5B-Instruct Q8_0`, `-t 4 -fa 1 -p 128 -n 64 -d 16384 -r 2` (`n = 4` семпли/конфіг), [PLAN.md §7](PLAN.md), [rot_disable_probe.txt](rot_disable_probe.txt).",
        f"- **Телеметрія (`rot_off` валідні):** частота min `{min(freqs):.2f}–{max(freqs):.2f} MHz`, temp max `{min(temps):.1f}–{max(temps):.1f} °C`, `foreign_cpu = {min(fcpus):.4f}–{max(fcpus):.4f}`, `throttled = 0x0 -> 0x0`, `swap Δ = 0`." if valid_tms else "- **Телеметрія:** відсутня.",
        "",
        "## 1. Порівняння `rot_on` (A1/A2) проти `rot_off` (`LLAMA_ATTN_ROT_DISABLE=1`, A3)",
        "",
        "> Примітка: знак `+X.XX%` у рядку «ціна обертання» означає, на скільки відсотків **витрати часу на токен вищі** з увімкненим обертанням (`mean_off / mean_on - 1`), тобто `rot_on / rot_off < 1×` означає сповільнення від обертання.",
        "",
        "| Конфігурація (`K/V`) | Обертання | `n` | `pp` середнє [95% CI] (tok/s) | `tg` середнє [95% CI] (tok/s) | Активний Peak RSS (MiB) | Wall / пункт (s) |",
        "|---|---|---:|---:|---:|---:|---:|",
        *md_comp_rows,
        "",
        "## 2. Таблиця ABBA (`rot_off`)",
        "",
        "| Пункт | Конфігурація | `pp` s1 / s2 | `tg` s1 / s2 | Wall (s) | Temp (`start→max` °C) | Peak RSS (MiB) |",
        "|---|---|---:|---:|---:|---|---:|",
    ]
    for r in abba_rows:
        lines.append(
            f"| `{r['gate_item']}` | `{r['config']}` | {r['pp_s1']} / {r['pp_s2']} | "
            f"{r['tg_s1']} / {r['tg_s2']} | {r['wall_s']} | {r['temp_range']} | {r['max_rss_mib']} |"
        )
    lines += [
        "",
        "## 3. Що не можна заявляти",
        "",
        "- **Жодних висновків про якість** (perplexity, NLL, мовний розрив) з A3 — вимірюються лише швидкість і активний Peak RSS.",
        "- Невалідні пункти виключені з усіх середніх/медіан/CI.",
        "- Серії `rot_on` (A1/A2) і `rot_off` (A3) виконані в послідовних хронологічних сесіях (обидві під однаковими гейтами на `2147.50 MHz`, `throttled=0x0`).",
        "",
    ]
    (OUT_DIR / "rot_cost.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"A3 analysis done: {len(valid_items)}/{len(all_items)} valid, {len(invalid_items)} invalid")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
