#!/usr/bin/env python3
"""C5, DESCRIPTIVE (PLAN.md section 5): the Qwen2.5 rows of T53's table_realkv.csv (1.5B on a laptop CPU, 7B on a Kaggle T4) next to the rows of C5
(14B, 32B and the 7B anchor on a Colab A100), for four KV configurations. No statistics are computed here (the intervals are those of
`analyze_realkv(_large).py`), no verdict, and rows of different devices are never merged: the `device` column says what ran where.

    realkv_large_size_table.py --t53 <T53 table_realkv.csv> --c5 results/2026-12-19_realkv_large/table_realkv.csv --out results/2026-12-19_realkv_large/size_table.csv
"""
import argparse
import csv

CONFIGS = [("q8_0", "q8_0"), ("q4_0", "f16"), ("f16", "q4_0"), ("q4_0", "q4_0")]
DEVICE = {"cpu": "laptop CPU (T53)", "cuda": "Kaggle T4 CUDA (T53)", "cuda-a100": "Colab A100 CUDA (C5)"}
ORDER = {"qwen2.5-1.5b": 0, "qwen2.5-7b": 1, "qwen2.5-14b": 2, "qwen2.5-32b": 3}


def load(path, only_q8=True):
    rows = []
    for r in csv.DictReader(open(path)):
        if r["model"].startswith("qwen2.5-") and r["model"] in ORDER and r["wtype"].lower() == "q8_0" and r["corpus"] == "flores32":
            rows.append(r)
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--t53", required=True)
    ap.add_argument("--c5", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = load(a.t53) + load(a.c5)
    # T53's qwen2.5-1.5b exists on cpu with Q8_0 and F16 weights: Q8_0 only here (the weight type of C5)
    rows = [r for r in rows if (r["type_k"], r["type_v"]) in CONFIGS]
    rows.sort(key=lambda r: (ORDER[r["model"]], r["backend"], CONFIGS.index((r["type_k"], r["type_v"]))))
    f = lambda r, k: f"{float(r[k]):+.2f} [{float(r[k + '_lo']):+.2f}, {float(r[k + '_hi']):+.2f}]"  # noqa: E731
    out = []
    for r in rows:
        out.append(dict(model=r["model"], device=DEVICE.get(r["backend"], r["backend"]), v2_status=r["v2_status"], k=r["type_k"], v=r["type_v"],
                        rel_en_pct=f(r, "rel_en_pp"), rel_uk_pct=f(r, "rel_l_pp"), R_pp=f(r, "R_pp"), kv_bytes_per_token=r["kv_bytes_per_token"]))
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print("| model | device | V2 | K | V | rel EN, % | rel UK, % | R, pp |")
    print("|---|---|---|---|---|---|---|---|")
    for o in out:
        print(f"| {o['model']} | {o['device']} | {o['v2_status']} | {o['k']} | {o['v']} | {o['rel_en_pct']} | {o['rel_uk_pct']} | {o['R_pp']} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
