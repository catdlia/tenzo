#!/usr/bin/env python3
"""Markdown tables for REALKV_REPORT.md from table_realkv.csv and verdict.json (no model is run).

    python3 scripts/realkv_md_tables.py [RUN_DIR] > table_realkv.md

Every row carries engine, backend, weight type and the thread count of its run (the regime must be visible in each row).
"""
import csv
import json
import pathlib
import sys

RUN = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "results/2026-12-19_realkv")


def f(x, d=2):
    return "—" if x in ("", "nan", None) else f"{float(x):.{d}f}"


def ci(r, k, d=2):
    return f"{f(r[k], d)} [{f(r[k + '_lo'], d)}, {f(r[k + '_hi'], d)}]"


def main() -> int:
    rows = list(csv.DictReader(open(RUN / "table_realkv.csv", encoding="utf-8")))
    print("| model | engine / backend / weights / threads | V2 | corpus (L − EN) | K/V | KV KiB/token | rel. loss EN, % | rel. loss L, % | R, pp |")
    print("|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        kib = "—" if r["kv_bytes_per_token"] in ("", "None") else f"{float(r['kv_bytes_per_token']) / 1024:.1f}"
        print(f"| {r['model']} | {r['engine']} {r['commit']} / {r['backend']} / {r['wtype']} / {r['threads']} | {r.get('v2_status', '')} | {r['corpus']} ({r['language'].upper()}) "
              f"| {r['type_k']}/{r['type_v']} | {kib} | {ci(r, 'rel_en_pp')} | {ci(r, 'rel_l_pp')} | {ci(r, 'R_pp')} |")
    vp = RUN / "verdict.json"
    if vp.exists():
        v = json.loads(vp.read_text(encoding="utf-8"))
        print("\n| run | V2 | P1 q8_0/q8_0 | P2 q4_0/q4_0 | P3 ΔR (V-only − K-only) | P4 ΔR (protect K − protect V) |")
        print("|---|---|---|---|---|---|")
        for k, r in v["runs"].items():
            def cell(p):
                x = r.get(p)
                if not x:
                    return "not evaluated"
                if "dR" in x:
                    return f"{x['verdict']}: {x['dR']:.2f} [{x['dR_ci'][0]:.2f}, {x['dR_ci'][1]:.2f}]"
                return f"{x['verdict']}: R = {x['R']:.2f} [{x['R_ci'][0]:.2f}, {x['R_ci'][1]:.2f}]"
            tag = "exploratory, not counted: " if str(r.get("v2_status", "")).startswith("n/a") else ""
            print(f"| {k} | {r.get('v2_status', '')} | " + " | ".join(tag + cell(p) for p in ("P1", "P2", "P3", "P4")) + " |")
        print("\n| pair | V2 base / adapted | corpus | verdict | κ base → adapted | manipulation: κ(base) − κ(adapted) | ratio_lt4 base → adapted | Δ ratio_lt4 |")
        print("|---|---|---|---|---|---|---|---|")
        for p in v["pairs"]:
            if p["verdict"] == "not_evaluated":
                print(f"| {p['pair']} | | {p['corpus']} | not_evaluated | | | | |")
                continue
            man, rl, d = p["manipulation_kappa_base_minus_adapted"], p["ratio_lt4"], p.get("ratio_lt4_base_minus_adapted")
            print(f"| {p['pair']} | {p.get('v2_status', {}).get('base', '')} / {p.get('v2_status', {}).get('adapted', '')} | {p['corpus']} | {p['verdict']} | {p['kappa']['base']:.3f} → {p['kappa']['adapted']:.3f} "
                  f"| {man['diff']:.3f} [{man['ci'][0]:.3f}, {man['ci'][1]:.3f}] | {rl['base']:.2f} → {rl['adapted']:.2f} "
                  f"| {'—' if not d else f'{d['diff']:.2f} [{d['ci'][0]:.2f}, {d['ci'][1]:.2f}]'} |")
        for k, r in v.get("replicate", {}).items():
            print(f"\nReplicate {k}: {r['status']} {r['rules']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
