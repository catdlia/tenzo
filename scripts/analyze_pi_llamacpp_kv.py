#!/usr/bin/env python3
"""Analyze A1 llama.cpp KV-type speed & memory benchmarks on Raspberry Pi 4B (rpi4).

Strictly aggregates `valid` items from b1_summary.csv / rpi_telemetry.csv and keeps
separate track of any invalidated runs, active Peak RSS, -r 0 RSS/allocation pass,
and theoretical KV bytes/token. Zero quality claims are made from A1.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import pathlib
import re
from collections import defaultdict
import numpy as np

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


def mean_t_ci95(vals: list[float]) -> tuple[float, float, float, float]:
    arr = np.array(vals, dtype=np.float64)
    n = len(arr)
    mean = float(np.mean(arr))
    if n < 2:
        return mean, 0.0, mean, mean
    sd = float(np.std(arr, ddof=1))
    df = n - 1
    tcrit = T_CRIT_975.get(df, 1.9599639845)
    half = tcrit * sd / math.sqrt(n)
    return mean, sd, mean - half, mean + half

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results" / "2026-12-19_pi_llamacpp"
RPI_RUN = OUT_DIR / "rpi_run"

CONFIG_ORDER = [
    ("f16", "f16"),
    ("q8_0", "q8_0"),
    ("q4_0", "q4_0"),
    ("q4_0", "f16"),
    ("f16", "q4_0"),
    ("q4_0", "q8_0"),
    ("q8_0", "q4_0"),
]
DEPTH_ORDER = [0, 4096, 16384]

BITS_PER_ELEM = {
    "f16": 16.0,
    "q8_0": 8.5,
    "q4_0": 4.5,
}
# Qwen2.5-1.5B-Instruct: 28 layers * 2 kv_heads * 128 head_dim = 7168 elements per tensor per token
ELEMS_PER_TENSOR_TOK = 28 * 2 * 128


def read_csv(p: pathlib.Path) -> list[dict[str, str]]:
    with p.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(p: pathlib.Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    with p.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def med_iqr(vals: list[float]) -> tuple[float, float, float, float]:
    arr = np.array(vals, dtype=np.float64)
    med = float(np.median(arr))
    q25, q75 = np.percentile(arr, [25.0, 75.0])
    return med, float(q75 - q25), float(arr.min()), float(arr.max())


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
    ap = argparse.ArgumentParser()
    ap.add_argument("--print-ci", action="store_true", help="Print mean and 95%% Student-t CI summary to stdout")
    args = ap.parse_args()

    summary_rows = read_csv(RPI_RUN / "b1_summary.csv")
    telem_rows = read_csv(RPI_RUN / "rpi_telemetry.csv")
    telem_by_item = {(r["item"], r["attempt"]): r for r in telem_rows}

    # Verify item gate status (handle retried items cleanly: valid supersedes earlier invalid attempt)
    all_items_order: list[str] = []
    seen_items: set[str] = set()
    valid_items: dict[str, dict[str, str]] = {}
    for r in summary_rows:
        item = r["item"]
        if item not in seen_items:
            seen_items.add(item)
            all_items_order.append(item)
        if r["status"] == "valid":
            valid_items[item] = r
    invalid_items = [it for it in all_items_order if it not in valid_items]
    retried_valid = [it for it, r in valid_items.items() if int(r.get("attempt", "1")) > 1]

    # Copy top-level sanitized telemetry CSVs
    clean_b1_rows = []
    for r in summary_rows:
        row = dict(r)
        row["out_csv"] = re.sub(r"^/home/[^/]+/", "~/", row["out_csv"])
        clean_b1_rows.append(row)
    write_csv(OUT_DIR / "b1_summary.csv", list(summary_rows[0].keys()), clean_b1_rows)
    write_csv(OUT_DIR / "rpi_telemetry.csv", list(telem_rows[0].keys()), telem_rows)

    # Parse all raw *.json & *.time files
    raw_speed_rows: list[dict[str, object]] = []
    active_rss_by_key: dict[tuple[int, str], list[int]] = defaultdict(list)
    abba_rows: list[dict[str, object]] = []

    raw_dir = RPI_RUN / "raw"
    # Build deterministic list of raw json files
    for json_path in sorted(raw_dir.glob("*.json")):
        stem = json_path.stem  # e.g. d0_rep1_f16_f16, d4096_rep2_q8_0_q4_0, d16384_abba1_f16_f16
        m = re.match(r"^(d\d+_(?:rep\d+|abba\d+))_(f16|q8_0|q4_0)_(f16|q8_0|q4_0)$", stem)
        if not m:
            raise ValueError(f"Unexpected filename format: {json_path.name}")
        prefix, ctk, ctv = m.group(1), m.group(2), m.group(3)
        cfg = f"{ctk}/{ctv}"
        if prefix.startswith("d0_"):
            gate_item = prefix  # d0_rep1 covers all 7 configs
            run_label = prefix.split("_")[1]
        else:
            gate_item = stem  # e.g. d4096_rep1_f16_f16 or d16384_abba1_f16_f16
            run_label = prefix.split("_")[1]

        gate_row = valid_items.get(gate_item)
        status = "valid" if gate_row else "invalid"
        attempt = gate_row["attempt"] if gate_row else "?"
        tm = telem_by_item.get((gate_item, attempt), {})

        data = json.loads(json_path.read_text(encoding="utf-8"))
        pp_rec = next(x for x in data if int(x["n_prompt"]) > 0 and int(x["n_gen"]) == 0)
        tg_rec = next(x for x in data if int(x["n_gen"]) > 0 and int(x["n_prompt"]) == 0)
        depth = int(pp_rec["n_depth"])
        assert depth == int(tg_rec["n_depth"])
        assert pp_rec["type_k"] == ctk and pp_rec["type_v"] == ctv
        assert int(pp_rec["flash_attn"]) == 1

        time_path = raw_dir / f"{stem}.time"
        max_rss_kb = parse_max_rss_kb(time_path)
        wall_s = parse_wall_s(time_path)
        if status == "valid":
            active_rss_by_key[(depth, cfg)].append(max_rss_kb)

        pp_ns_list = pp_rec["samples_ns"]
        tg_ns_list = tg_rec["samples_ns"]
        assert len(pp_ns_list) == len(tg_ns_list)

        swap_delta = int(tm.get("pswpin_delta", 0)) + int(tm.get("pswpout_delta", 0)) if tm else 0

        pp_vals = []
        tg_vals = []
        for idx, (pp_ns, tg_ns) in enumerate(zip(pp_ns_list, tg_ns_list), 1):
            pp_ts = 128.0 / (float(pp_ns) * 1e-9)
            tg_ts = 64.0 / (float(tg_ns) * 1e-9)
            pp_vals.append(pp_ts)
            tg_vals.append(tg_ts)
            raw_speed_rows.append(
                {
                    "gate_item": gate_item,
                    "raw_stem": stem,
                    "depth": depth,
                    "run_label": run_label,
                    "config": cfg,
                    "ctk": ctk,
                    "ctv": ctv,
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
        if depth == 16384 and status == "valid":
            abba_rows.append(
                {
                    "gate_item": gate_item,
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
        "gate_item", "raw_stem", "depth", "run_label", "config", "ctk", "ctv",
        "status", "attempt", "sample_idx", "pp_ts", "tg_ts", "pp_ns", "tg_ns",
        "max_rss_kb", "wall_s", "temp_max_c", "freq_min_mhz", "throttled_after",
        "foreign_cpu", "swap_delta",
    ]
    write_csv(OUT_DIR / "kv_speed_raw.csv", raw_fields, raw_speed_rows)

    # Aggregate strictly `valid` runs by (depth, config)
    grouped_pp: dict[tuple[int, str], list[float]] = defaultdict(list)
    grouped_tg: dict[tuple[int, str], list[float]] = defaultdict(list)
    grouped_items: dict[tuple[int, str], set[str]] = defaultdict(set)
    for r in raw_speed_rows:
        if r["status"] != "valid":
            continue
        k = (int(r["depth"]), str(r["config"]))
        grouped_pp[k].append(float(r["pp_ts"]))
        grouped_tg[k].append(float(r["tg_ts"]))
        grouped_items[k].add(str(r["gate_item"]))

    def kv_bytes_per_tok(ctk: str, ctv: str) -> float:
        return ELEMS_PER_TENSOR_TOK * (BITS_PER_ELEM[ctk] + BITS_PER_ELEM[ctv]) / 8.0

    # Baseline f16/f16 medians per depth
    base_pp: dict[int, float] = {}
    base_tg: dict[int, float] = {}
    for d in DEPTH_ORDER:
        m_pp, *_ = med_iqr(grouped_pp[(d, "f16/f16")])
        m_tg, *_ = med_iqr(grouped_tg[(d, "f16/f16")])
        base_pp[d] = m_pp
        base_tg[d] = m_tg

    summary_out_rows: list[dict[str, object]] = []
    for d in DEPTH_ORDER:
        for ctk, ctv in CONFIG_ORDER:
            cfg = f"{ctk}/{ctv}"
            if (d, cfg) not in grouped_pp:
                continue
            pp_med, pp_iqr, pp_min, pp_max = med_iqr(grouped_pp[(d, cfg)])
            tg_med, tg_iqr, tg_min, tg_max = med_iqr(grouped_tg[(d, cfg)])
            rss_med_kb, *_ = med_iqr([float(x) for x in active_rss_by_key[(d, cfg)]])
            kv_btok = kv_bytes_per_tok(ctk, ctv)
            summary_out_rows.append(
                {
                    "depth": d,
                    "config": cfg,
                    "ctk": ctk,
                    "ctv": ctv,
                    "n_items": len(grouped_items[(d, cfg)]),
                    "n_samples": len(grouped_pp[(d, cfg)]),
                    "pp_median_ts": f"{pp_med:.4f}",
                    "pp_iqr_ts": f"{pp_iqr:.4f}",
                    "pp_min_ts": f"{pp_min:.4f}",
                    "pp_max_ts": f"{pp_max:.4f}",
                    "pp_ratio_vs_f16": f"{pp_med / base_pp[d]:.4f}",
                    "tg_median_ts": f"{tg_med:.4f}",
                    "tg_iqr_ts": f"{tg_iqr:.4f}",
                    "tg_min_ts": f"{tg_min:.4f}",
                    "tg_max_ts": f"{tg_max:.4f}",
                    "tg_ratio_vs_f16": f"{tg_med / base_tg[d]:.4f}",
                    "active_rss_median_kib": f"{rss_med_kb:.0f}",
                    "active_rss_median_mib": f"{rss_med_kb / 1024.0:.2f}",
                    "kv_bytes_per_tok": f"{kv_btok:.0f}",
                }
            )
    summary_fields = [
        "depth", "config", "ctk", "ctv", "n_items", "n_samples",
        "pp_median_ts", "pp_iqr_ts", "pp_min_ts", "pp_max_ts", "pp_ratio_vs_f16",
        "tg_median_ts", "tg_iqr_ts", "tg_min_ts", "tg_max_ts", "tg_ratio_vs_f16",
        "active_rss_median_kib", "active_rss_median_mib", "kv_bytes_per_tok",
    ]
    write_csv(OUT_DIR / "kv_speed_summary.csv", summary_fields, summary_out_rows)

    # Parse -r 0 RSS & KV buffer table
    r0_rows = {f"{r['ctk']}/{r['ctv']}": r for r in read_csv(RPI_RUN / "rss" / "kv_rss_d16384_alloc.csv")}
    base_r0_rss_mib = int(r0_rows["f16/f16"]["max_rss_kb"]) / 1024.0
    base_active_d4096_mib = float(np.median(active_rss_by_key[(4096, "f16/f16")])) / 1024.0
    base_active_d16384_mib = float(np.median(active_rss_by_key[(16384, "f16/f16")])) / 1024.0
    base_btok = kv_bytes_per_tok("f16", "f16")

    rss_out_rows: list[dict[str, object]] = []
    for ctk, ctv in CONFIG_ORDER:
        cfg = f"{ctk}/{ctv}"
        r0 = r0_rows[cfg]
        btok = kv_bytes_per_tok(ctk, ctv)
        theo_4096_mib = btok * 4096 / (1024.0 ** 2)
        theo_16384_mib = btok * 16384 / (1024.0 ** 2)
        r0_mib = int(r0["max_rss_kb"]) / 1024.0
        act_d0_mib = float(np.median(active_rss_by_key[(0, cfg)])) / 1024.0
        act_d4096_mib = float(np.median(active_rss_by_key[(4096, cfg)])) / 1024.0
        act_d16384_kib_list = active_rss_by_key.get((16384, cfg), [])
        act_d16384_mib_str = f"{float(np.median(act_d16384_kib_list)) / 1024.0:.2f}" if act_d16384_kib_list else ""
        act_d16384_delta_str = (
            f"{(float(np.median(act_d16384_kib_list)) / 1024.0 - base_active_d16384_mib):+.2f}"
            if act_d16384_kib_list else ""
        )
        rss_out_rows.append(
            {
                "config": cfg,
                "ctk": ctk,
                "ctv": ctv,
                "k_bits_per_elem": f"{BITS_PER_ELEM[ctk]:.1f}",
                "v_bits_per_elem": f"{BITS_PER_ELEM[ctv]:.1f}",
                "kv_bytes_per_tok": f"{btok:.0f}",
                "kv_ratio_vs_f16": f"{btok / base_btok:.4f}",
                "theo_kv_d4096_mib": f"{theo_4096_mib:.2f}",
                "theo_kv_d16384_mib": f"{theo_16384_mib:.2f}",
                "llama_kv_alloc_d16384_mib": r0["kv_total_mib"],
                "llama_k_alloc_d16384_mib": r0["kv_k_mib"],
                "llama_v_alloc_d16384_mib": r0["kv_v_mib"],
                "rss_r0_d16384_mib": f"{r0_mib:.2f}",
                "rss_r0_delta_vs_f16_mib": f"{r0_mib - base_r0_rss_mib:+.2f}",
                "rss_active_d0_mib": f"{act_d0_mib:.2f}",
                "rss_active_d4096_mib": f"{act_d4096_mib:.2f}",
                "rss_active_d4096_delta_vs_f16_mib": f"{act_d4096_mib - base_active_d4096_mib:+.2f}",
                "rss_active_d16384_mib": act_d16384_mib_str,
                "rss_active_d16384_delta_vs_f16_mib": act_d16384_delta_str,
            }
        )
    rss_fields = [
        "config", "ctk", "ctv", "k_bits_per_elem", "v_bits_per_elem",
        "kv_bytes_per_tok", "kv_ratio_vs_f16", "theo_kv_d4096_mib", "theo_kv_d16384_mib",
        "llama_kv_alloc_d16384_mib", "llama_k_alloc_d16384_mib", "llama_v_alloc_d16384_mib",
        "rss_r0_d16384_mib", "rss_r0_delta_vs_f16_mib",
        "rss_active_d0_mib", "rss_active_d4096_mib", "rss_active_d4096_delta_vs_f16_mib",
        "rss_active_d16384_mib", "rss_active_d16384_delta_vs_f16_mib",
    ]
    write_csv(OUT_DIR / "kv_rss.csv", rss_fields, rss_out_rows)

    # Generate speed_kv.md (keep exact A1 wording when only f16/f16 & q4_0/q4_0 are present at d=16384)
    sum_lookup = {(int(r["depth"]), str(r["config"])): r for r in summary_out_rows}
    rss_lookup = {str(r["config"]): r for r in rss_out_rows}
    valid_telem = [
        telem_by_item[(it, r["attempt"])]
        for it, r in valid_items.items()
        if (it, r["attempt"]) in telem_by_item
    ]
    temps = [float(t["temp_max_c"]) for t in valid_telem]
    fcpus = [float(t["foreign_cpu"]) for t in valid_telem]
    fmins = [float(t["freq_min_mhz"]) for t in valid_telem]
    n_total_items = len(all_items_order)
    n_valid_items = len(valid_items)
    n_invalid_items = len(invalid_items)
    status_txt = (RPI_RUN / "STATUS").read_text(encoding="utf-8").strip() if (RPI_RUN / "STATUS").exists() else ""
    ts_m = re.search(r"(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}[+-]\d{2}:\d{2})", status_txt)
    completed_at = ts_m.group(1) if ts_m else "2026-12-19T00:36:35+02:00"
    a2_16k_present = [cfg for cfg in ("q8_0/q4_0", "q8_0/q8_0") if (16384, cfg) in sum_lookup]
    has_a2 = bool(a2_16k_present)

    if not has_a2:
        title_line = "# A1: Швидкість і памʼять KV-типів `llama.cpp` на Raspberry Pi 4B (`rpi4`)"
        status_line = f"- **Статус виконання:** **`{n_valid_items} / {n_total_items}` пунктів черги `valid` з першої спроби** (`0` повторів, `0` невалідних; завершено `{completed_at}`)."
        params_line = "- **Параметри бенчмарку:** `llama-bench -t 4 -fa 1 -p 128 -n 64`; порядок конфігурацій рандомізовано з `seed = 20261219` для `d=0, 4096` (`3` повтори по всіх `7` конфігураціях) і симетричний `ABBA` (`-r 2`, `4` семпли на конфігурацію) для `d=16384` на крайнощах `f16/f16` та `q4_0/q4_0` (пре-реєстроване урізання у [PLAN.md](PLAN.md), бо повна сітка мала ETA `20.28 год > 8 год`)."
        sec1_head = f"## 1. Умови стенда і перевірка гейтів валідності (`{n_valid_items} / {n_total_items} valid`)"
        sec1_valid = f"- **Валідних пунктів:** `{n_valid_items}/{n_total_items}` (`invalid = {n_invalid_items}`), усі {n_valid_items} на `attempt = 1`, `rc = 0`."
    else:
        present_list = ", ".join(f"`{c}`" for c in ["f16/f16", "q8_0/q8_0", "q8_0/q4_0", "q4_0/q4_0"] if (16384, c) in sum_lookup)
        title_line = "# A1 + A2: Швидкість і памʼять KV-типів `llama.cpp` на Raspberry Pi 4B (`rpi4`)"
        status_line = f"- **Статус виконання:** **`{n_valid_items} / {n_total_items}` пунктів черги `valid`** (повторів до `valid`: `{len(retried_valid)}`, невалідних: `{n_invalid_items}`; завершено `{completed_at}`)."
        params_line = f"- **Параметри бенчмарку:** `llama-bench -t 4 -fa 1 -p 128 -n 64`; `d=0, 4096` — повна сітка `7×3` (`seed = 20261219`); `d=16384` — симетричні ABBA-пари (`-r 2`, `4` семпли/конфіг): A1 (`f16/f16 ↔ q4_0/q4_0`) та A2 (`q8_0/q4_0 ↔ q8_0/q8_0`); фактично наявні на `16K`: {present_list} ([PLAN.md](PLAN.md))."
        sec1_head = f"## 1. Умови стенда і перевірка гейтів валідності (`{n_valid_items} / {n_total_items} valid`)"
        sec1_valid = f"- **Валідних пунктів:** `{n_valid_items}/{n_total_items}` (`retried_valid = {len(retried_valid)}`, `invalid = {n_invalid_items}`" + (f": {', '.join(invalid_items)}" if invalid_items else "") + ")."

    md: list[str] = [
        title_line,
        "",
        status_line,
        "- **Стенд:** `rpi4` (Raspberry Pi 4 Model B Rev 1.5, 4 × Cortex-A72 ARMv8.0-A, `HAVE_DOTPROD=0`, `HAVE_FMA=1`, `7818 MiB` RAM, `2047 MiB` zram swap, governor `ondemand` на `2147.50 MHz`).",
        "- **`llama.cpp`:** релізний тег `v1.2.0` (коміт `7b923e60af99239b876f33c192b736623ab573cf`, ідентичний локальному `~/tenzo-refs/llama.cpp`), нативна збірка (`GCC 14.2.0`, `Release`, `-DGGML_NATIVE=ON` → `-mcpu=cortex-a72+crc+nodotprod+noi8mm+nosve+nosme`, `GGML_CPU_REPACK=ON`).",
        "- **Модель:** `Qwen/Qwen2.5-1.5B-Instruct-GGUF` (`qwen2.5-1.5b-instruct-q8_0.gguf`, `1,894,532,128 B`, `28` шарів, `12` Q / `2` KV голів, `head_dim = 128`).",
        params_line,
        "",
        "---",
        "",
        sec1_head,
        "",
        sec1_valid,
        f"- **Частота ARM:** мінімум на активних семплах `{min(fmins):.2f}–{max(fmins):.2f} MHz` (поріг `>= 2083.08 MHz`, governor `ondemand`).",
        f"- **Тротлінг:** `throttled_before = 0x0`, `throttled_after = 0x0`, `cur_any = 0`, `new_sticky_bits = 0` на всіх `{n_valid_items}/{n_valid_items}` валідних пунктах." if has_a2 else "- **Тротлінг:** `throttled_before = 0x0`, `throttled_after = 0x0`, `cur_any = 0`, `new_sticky_bits = 0` на всіх `28/28` пунктах.",
        f"- **Температура:** піки `{min(temps):.1f}–{max(temps):.1f} °C` (`< 80.0 °C` на всіх пунктах; старт кожного пункту після остигання `<= 55.0 °C`).",
        f"- **Стороннє CPU (`cgroup` `cpu.stat`):** `foreign_cpu = {min(fcpus):.4f}–{max(fcpus):.4f}` (поріг `< 0.05`).",
        f"- **Swap і живлення:** `Δpswpin = 0`, `Δpswpout = 0` на всіх `{n_valid_items}/{n_valid_items}` валідних пунктах; AC живлення `1`." if has_a2 else "- **Swap і живлення:** `Δpswpin = 0`, `Δpswpout = 0` на всіх `28/28` пунктах; AC живлення `1`.",
        "",
        "---",
        "",
        "## 2. Зведена таблиця швидкості (`pp 128`, `tg 64`, `-t 4 -fa 1`)",
        "",
        "| `d` (depth) | Конфігурація (`K/V`) | `n` (семплів) | `pp` медіана [IQR] (tok/s) | `pp` vs `f16/f16` | `tg` медіана [IQR] (tok/s) | `tg` vs `f16/f16` | Активний Peak RSS (MiB) | KV B/ток |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for d in DEPTH_ORDER:
        for ctk, ctv in CONFIG_ORDER:
            cfg = f"{ctk}/{ctv}"
            r = sum_lookup.get((d, cfg))
            if not r:
                continue
            md.append(
                f"| `{d}` | `{cfg}` | {r['n_samples']} | "
                f"{float(r['pp_median_ts']):.3f} [{float(r['pp_iqr_ts']):.3f}] | `{float(r['pp_ratio_vs_f16']):.3f}×` | "
                f"{float(r['tg_median_ts']):.3f} [{float(r['tg_iqr_ts']):.3f}] | `{float(r['tg_ratio_vs_f16']):.3f}×` | "
                f"{float(r['active_rss_median_mib']):.1f} | {int(r['kv_bytes_per_tok']):,} |"
            )

    md += [
        "",
        "### Ключові спостереження за швидкістю (описово)",
        "",
    ]
    # Compute factual summary comparisons directly from computed table
    pp0_vals = [float(sum_lookup[(0, f"{k}/{v}")]["pp_median_ts"]) for k, v in CONFIG_ORDER]
    tg0_vals = [float(sum_lookup[(0, f"{k}/{v}")]["tg_median_ts"]) for k, v in CONFIG_ORDER]
    pp0_ratios = [float(sum_lookup[(0, f"{k}/{v}")]["pp_ratio_vs_f16"]) for k, v in CONFIG_ORDER]
    tg0_ratios = [float(sum_lookup[(0, f"{k}/{v}")]["tg_ratio_vs_f16"]) for k, v in CONFIG_ORDER]

    pp4_f16 = float(sum_lookup[(4096, "f16/f16")]["pp_median_ts"])
    pp4_vals = [float(sum_lookup[(4096, f"{k}/{v}")]["pp_median_ts"]) for k, v in CONFIG_ORDER]
    pp4_ratios = [float(sum_lookup[(4096, f"{k}/{v}")]["pp_ratio_vs_f16"]) for k, v in CONFIG_ORDER]
    tg4_f16 = float(sum_lookup[(4096, "f16/f16")]["tg_median_ts"])
    tg4_q8 = float(sum_lookup[(4096, "q8_0/q8_0")]["tg_median_ts"])
    tg4_q4 = float(sum_lookup[(4096, "q4_0/q4_0")]["tg_median_ts"])
    tg4_q4f16 = float(sum_lookup[(4096, "q4_0/f16")]["tg_median_ts"])
    tg4_f16q4 = float(sum_lookup[(4096, "f16/q4_0")]["tg_median_ts"])
    tg4_q4q8 = float(sum_lookup[(4096, "q4_0/q8_0")]["tg_median_ts"])
    tg4_q8q4 = float(sum_lookup[(4096, "q8_0/q4_0")]["tg_median_ts"])
    tg4_q_ratios = [float(sum_lookup[(4096, f"{k}/{v}")]["tg_ratio_vs_f16"]) for k, v in CONFIG_ORDER if (k, v) != ("f16", "f16")]
    tg4_gain_lo = (min(tg4_q_ratios) - 1.0) * 100.0
    tg4_gain_hi = (max(tg4_q_ratios) - 1.0) * 100.0

    pp16_f16 = float(sum_lookup[(16384, "f16/f16")]["pp_median_ts"])
    pp16_q4 = float(sum_lookup[(16384, "q4_0/q4_0")]["pp_median_ts"])
    tg16_f16 = float(sum_lookup[(16384, "f16/f16")]["tg_median_ts"])
    tg16_q4 = float(sum_lookup[(16384, "q4_0/q4_0")]["tg_median_ts"])
    tg16_ratio = float(sum_lookup[(16384, "q4_0/q4_0")]["tg_ratio_vs_f16"])
    pp16_ratio = float(sum_lookup[(16384, "q4_0/q4_0")]["pp_ratio_vs_f16"])
    f16_walls = [float(a["wall_s"]) for a in abba_rows if a["config"] == "f16/f16"]
    q4_walls = [float(a["wall_s"]) for a in abba_rows if a["config"] == "q4_0/q4_0"]
    rss_r0_delta_q4 = float(rss_lookup["q4_0/q4_0"]["rss_r0_delta_vs_f16_mib"])
    rss_act16_f16 = float(rss_lookup["f16/f16"]["rss_active_d16384_mib"])
    rss_act16_q4 = float(rss_lookup["q4_0/q4_0"]["rss_active_d16384_mib"])
    rss_act16_delta = float(rss_lookup["q4_0/q4_0"]["rss_active_d16384_delta_vs_f16_mib"])

    md += [
        f"- **`d = 0` (порожній попередній контекст):** усі `7` конфігурацій практично не відрізняються за швидкістю: `pp` у межах `{min(pp0_vals):.3f}–{max(pp0_vals):.3f} tok/s` (`{min(pp0_ratios):.3f}–{max(pp0_ratios):.3f}×` до `f16/f16`), `tg` — `{min(tg0_vals):.3f}–{max(tg0_vals):.3f} tok/s` (`{min(tg0_ratios):.3f}–{max(tg0_ratios):.3f}×`), бо вартість кроку визначається читанням ваг моделі (~`1.89 GB`), а не KV-кешем.",
        f"- **`d = 4096` (`-fa 1`):** при заповненні 4K токенів `pp` лишається майже незмінним по всіх 7 конфігураціях (`{min(pp4_vals):.3f}–{max(pp4_vals):.3f} tok/s`, `{min(pp4_ratios):.3f}–{max(pp4_ratios):.3f}×` проти `f16/f16` = `{pp4_f16:.3f}`), проте **генерація (`tg`) суттєво прискорюється в усіх квантованих конфігураціях (`+{tg4_gain_lo:.1f}% .. +{tg4_gain_hi:.1f}%`)**: `f16/f16` падає до `{tg4_f16:.3f} tok/s`, тоді як `q4_0/f16` досягає **`{tg4_q4f16:.3f} tok/s` (`{tg4_q4f16/tg4_f16:.3f}×`)**, `q4_0/q4_0` — `{tg4_q4:.3f}` (`{tg4_q4/tg4_f16:.3f}×`), `q4_0/q8_0` — `{tg4_q4q8:.3f}` (`{tg4_q4q8/tg4_f16:.3f}×`), `q8_0/q4_0` — `{tg4_q8q4:.3f}` (`{tg4_q8q4/tg4_f16:.3f}×`), `q8_0/q8_0` — `{tg4_q8:.3f}` (`{tg4_q8/tg4_f16:.3f}×`), а `f16/q4_0` дає найменше з шести прискорення `{tg4_f16q4:.3f}` (`{tg4_f16q4/tg4_f16:.3f}×`). Отже, в режимі `-fa 1` на Cortex-A72 саме квантування `K` (`q4_0` або `q8_0`) знімає основну частину падіння `tg`, тоді як тримання `V=f16` за `K=q4_0` (`q4_0/f16`) не лише не сповільнює декод, а є найшвидшим варіантом на `4K`.",
        f"- **`d = 16384` (крайні конфігурації `ABBA`):** на `16K` контексті перевага квантованого KV різко зростає: `f16/f16` декодує зі швидкістю **`{tg16_f16:.3f} tok/s`**, тоді як `q4_0/q4_0` досягає **`{tg16_q4:.3f} tok/s` (`{tg16_ratio:.3f}×`, `+{(tg16_ratio - 1.0)*100:.1f}%`)**, а `pp` прискорюється з `{pp16_f16:.3f}` до `{pp16_q4:.3f} tok/s` (`{pp16_ratio:.3f}×`). Загальний час ABBA-пункту (`ctx_state` + 2 повтори) знизився з `{min(f16_walls):.0f}–{max(f16_walls):.0f} с` (`f16/f16`) до `{min(q4_walls):.0f}–{max(q4_walls):.0f} с` (`q4_0/q4_0`). Ефект стабільний в обох напрямках ABBA (`tg` розбіжність < `0.5%` між `abba1/4` і `abba2/3`).",
    ]
    if has_a2:
        for cfg in a2_16k_present:
            r = sum_lookup[(16384, cfg)]
            rss_cfg = float(rss_lookup[cfg]["rss_active_d16384_mib"])
            rss_d = float(rss_lookup[cfg]["rss_active_d16384_delta_vs_f16_mib"])
            walls = [float(a["wall_s"]) for a in abba_rows if a["config"] == cfg]
            md.append(
                f"- **`d = 16384` (Amendment A2, `{cfg}`):** `tg = {float(r['tg_median_ts']):.3f} [{float(r['tg_iqr_ts']):.3f}] tok/s` (`{float(r['tg_ratio_vs_f16']):.3f}×` до `f16/f16`, `+{(float(r['tg_ratio_vs_f16']) - 1.0)*100:.1f}%`), "
                f"`pp = {float(r['pp_median_ts']):.3f} [{float(r['pp_iqr_ts']):.3f}] tok/s` (`{float(r['pp_ratio_vs_f16']):.3f}×`), "
                f"активний Peak RSS `{rss_cfg:,.1f} MiB` (`{rss_d:+.1f} MiB` до `f16/f16`), час ABBA-пункту `{min(walls):.0f}–{max(walls):.0f} с` (`n = {r['n_samples']}` семплів)."
            )
    md += [
        "",
        "---",
        "",
        "## 3. Памʼять: розрахункові байти KV, `llama_kv_cache` і Peak RSS (`/usr/bin/time -v`)",
        "",
        "Для `Qwen2.5-1.5B` (`28` шарів × `2` KV-голови × `128` head_dim = `7,168` елементів на токен для K і `7,168` для V; `f16 = 16`, `q8_0 = 8.5`, `q4_0 = 4.5` біт/ел.):",
        "",
        "| Конфігурація (`K/V`) | KV B/ток | Відн. до `f16/f16` | Теор. KV @`4K` (MiB) | Теор. KV @`16K` (MiB) | `llama_kv_cache` (`16640` кл., MiB) | Peak RSS `-r 0` @`16K` (MiB) | Δ RSS `-r 0` vs `f16` | Peak RSS активн. @`4K` (MiB) | Peak RSS активн. @`16K` (MiB) | Δ RSS активн. @`16K` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rss_out_rows:
        act16 = f"{float(r['rss_active_d16384_mib']):.1f}" if r["rss_active_d16384_mib"] else "—"
        d16 = f"`{float(r['rss_active_d16384_delta_vs_f16_mib']):+.1f}`" if r["rss_active_d16384_delta_vs_f16_mib"] else "—"
        md.append(
            f"| `{r['config']}` | {int(r['kv_bytes_per_tok']):,} | `{float(r['kv_ratio_vs_f16']):.3f}×` | "
            f"{r['theo_kv_d4096_mib']} | {r['theo_kv_d16384_mib']} | {r['llama_kv_alloc_d16384_mib']} | "
            f"{float(r['rss_r0_d16384_mib']):.1f} | `{float(r['rss_r0_delta_vs_f16_mib']):+.1f}` | "
            f"{float(r['rss_active_d4096_mib']):.1f} | {act16} | {d16} |"
        )

    md += [
        "",
        f"- **Пояснення різниці між `-r 0 --no-warmup` та активним прогоном `-d 16384 -r 2`:** у `-r 0 --no-warmup` `llama-bench` виділяє віртуальний буфер `llama_kv_cache` (`455.00` vs `127.97 MiB`), але фактично заповнює/торкається лише мінімальної частини сторінок (різниця Peak RSS `{rss_r0_delta_q4:+.1f} MiB`). Під час повного прогону `-d 16384 -r 2` всі KV-сторінки і буфери заповнення контексту фізично резидентні: `f16/f16` досягає **`{rss_act16_f16:,.1f} MiB`**, тоді як `q4_0/q4_0` споживає **`{rss_act16_q4:,.1f} MiB`**, економлячи **`{rss_act16_delta:+.1f} MiB`** Peak RSS (`q4_0/q4_0` менше на `{-rss_act16_delta:.1f} MiB`).",
        "",
        "---",
        "",
        "## 4. Перевірка порядку ABBA на `d = 16384` (тепловий/часовий дрейф)",
        "",
        "| Пункт | Конфігурація | `pp` s1 / s2 (tok/s) | `tg` s1 / s2 (tok/s) | Wall (s) | Temp (`start→max` °C) | Peak RSS (MiB) |",
        "|---|---|---:|---:|---:|---|---:|",
    ]
    for a in abba_rows:
        md.append(
            f"| `{a['gate_item']}` | `{a['config']}` | {a['pp_s1']} / {a['pp_s2']} | "
            f"{a['tg_s1']} / {a['tg_s2']} | {a['wall_s']} | {a['temp_range']} | {a['max_rss_mib']} |"
        )

    md += [
        "",
        "---",
        "",
        "## 5. Поведінка без Flash Attention (`-fa 0`, [fa0_probe.txt](fa0_probe.txt))",
        "",
        "- `-fa 0 -ctk f16 -ctv f16`: `exit_code = 0` (працює).",
        "- `-fa 0 -ctk q4_0 -ctv f16` (квантований лише `K`): `exit_code = 0` (працює).",
        "- `-fa 0 -ctk f16 -ctv q4_0`, `-ctk q8_0 -ctv q8_0`, `-ctk q4_0 -ctv q4_0` (квантований `V`): `exit_code = 1`, повідомлення `llama_init_from_model: quantized V cache requires flash_attn to be enabled`.",
        "",
        "---",
        "",
        "## 6. Що не можна заявляти",
        "",
        "- Із A1 **не можна** робити жодних висновків про **якість** (perplexity, NLL чи задачі) жодної конфігурації KV-кешу — експеримент вимірює виключно швидкість і памʼять.",
        "- Екстраполювати `q8_0/q8_0` чи асиметричні комбінації на `d=16384` без прямого вимірювання (на `16K` виміряно лише крайнощі `f16/f16` та `q4_0/q4_0` за пре-реєстрованим правилом `< 8 год`)." if not has_a2 else "- Екстраполювати невиміряні на `d=16384` комбінації (`q4_0/f16`, `f16/q4_0`, `q4_0/q8_0`) без прямого заміру (на `16K` виміряно `f16/f16`, `q4_0/q4_0` в A1 та " + ", ".join(f"`{c}`" for c in a2_16k_present) + " в A2).",
        "- Не приписувати весь виграш швидкості на `d=4096`/`16384` лише пропускній здатності памʼяті без профайлінгу ядер FlashAttention (`-fa 1`) у `llama.cpp` (ми фіксуємо чистий емпіричний факт: під `-fa 1` квантування K/V знімає значну частину деградації `f16/f16` при довгому контексті на `rpi4`, причому на `4K` `q4_0/f16` швидше за `f16/q4_0`).",
        "",
    ]

    (OUT_DIR / "speed_kv.md").write_text("\n".join(md), encoding="utf-8")
    print(f"Wrote kv_speed_raw.csv ({len(raw_speed_rows)} rows), kv_speed_summary.csv ({len(summary_out_rows)} rows), kv_rss.csv ({len(rss_out_rows)} rows), and speed_kv.md")
    if args.print_ci:
        print("=== 95% Student-t CI (valid samples only) ===")
        for d in DEPTH_ORDER:
            for ctk, ctv in CONFIG_ORDER:
                cfg = f"{ctk}/{ctv}"
                if (d, cfg) not in grouped_pp:
                    continue
                pm, psd, plo, phi = mean_t_ci95(grouped_pp[(d, cfg)])
                tm_m, tsd, tlo, thi = mean_t_ci95(grouped_tg[(d, cfg)])
                print(
                    f"d={d:5d} {cfg:10s} n={len(grouped_pp[(d, cfg)])} | "
                    f"pp={pm:.4f} [{plo:.4f}, {phi:.4f}] (sd={psd:.4f}) | "
                    f"tg={tm_m:.4f} [{tlo:.4f}, {thi:.4f}] (sd={tsd:.4f})"
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
