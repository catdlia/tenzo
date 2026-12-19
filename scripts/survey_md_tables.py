#!/usr/bin/env python3
"""Render markdown tables for SURVEY_REPORT.md from table_survey.csv and verdict.json."""
import csv
import json
import pathlib
import sys

RUN = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "results/2026-12-19_survey")


def f(x, d=2):
    return "—" if x in ("", "nan", "None", None) else f"{float(x):.{d}f}"


def ci(r, k, d=2):
    return f"{f(r[k], d)} [{f(r[k + '_lo'], d)}, {f(r[k + '_hi'], d)}]"


def main() -> int:
    rows = list(csv.DictReader(open(RUN / "table_survey.csv", encoding="utf-8")))
    print("| model | engine / backend / weights / threads | V2 | corpus (L − EN) | K/V | KV KiB/tok | rel. loss EN, % | rel. loss L, % | R, pp |")
    print("|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        kib = "—" if r["kv_bytes_per_token"] in ("", "None") else f"{float(r['kv_bytes_per_token']) / 1024:.1f}"
        print(
            f"| {r['model']} | {r['engine']} {r['commit']} / {r['backend']} / {r['wtype']} / {r['threads']} "
            f"| {r.get('v2_status', '')} | {r['corpus']} ({r['language'].upper()}) "
            f"| {r['type_k']}/{r['type_v']} | {kib} | {ci(r, 'rel_en_pp')} | {ci(r, 'rel_l_pp')} | {ci(r, 'R_pp')} |"
        )
    vp = RUN / "verdict.json"
    if vp.exists():
        v = json.loads(vp.read_text(encoding="utf-8"))
        for key in ("P12a", "P12a_rot_off", "P12b", "P12b_rot_off"):
            if v.get(key):
                title = key.replace("_rot_off", " (rot off)")
                if key in ("P12a", "P12b") and v.get(key + "_rot_off"):
                    title = f"{key} (rot on)"
                print(f"\n### {title}")
                print("| run | K/V | verdict | rel_EN, % [95% CI] |")
                print("|---|---|---|---|")
                for rk, cfgs in v[key].items():
                    for c, x in cfgs.items():
                        print(f"| {rk} | {c} | {x['verdict']} | {x['rel_en_pp']:.2f} [{x['rel_en_ci'][0]:.2f}, {x['rel_en_ci'][1]:.2f}] |")
        for key in ("P12c", "P12c_rot_off"):
            if v.get(key):
                title = "P12c (q8_0/q8_0, rot off)" if key.endswith("_rot_off") else "P12c (q8_0/q8_0, rot on)"
                print(f"\n### {title}")
                print("| run | verdict | R, pp [95% CI] |")
                print("|---|---|---|")
                for rk, x in v[key].items():
                    print(f"| {rk} | {x['verdict']} | {x['R_pp']:.2f} [{x['R_ci'][0]:.2f}, {x['R_ci'][1]:.2f}] |")
        if v.get("rot_on_vs_off"):
            print("\n### Rotation on vs off (Q8_0, FLORES-32 UK)")
            print("| model | K/V | rel_EN on | rel_EN off | Δrel_EN (off−on) | R on | R off | ΔR (off−on) [95% CI] | f16/f16 ΔPPL EN/UK |")
            print("|---|---|---|---|---|---|---|---|---|")
            for mk, entry in v["rot_on_vs_off"].items():
                dp_en = entry["f16_ppl_diff"]["en"]
                dp_uk = entry["f16_ppl_diff"]["uk"]
                for c, x in entry["configs"].items():
                    print(
                        f"| {mk} | {c} | {x['rel_en_on']:.2f} | {x['rel_en_off']:.2f} "
                        f"| {x['delta_rel_en_off_minus_on']:+.2f} | {x['R_on']:+.2f} | {x['R_off']:+.2f} "
                        f"| {x['delta_R_off_minus_on']:+.2f} [{x['delta_R_ci'][0]:+.2f}, {x['delta_R_ci'][1]:+.2f}] "
                        f"| {dp_en:+.4f}/{dp_uk:+.4f} |"
                    )
        if v.get("P12d"):
            print("\n### P12d (rel_EN >= 1%)")
            print("| cell | verdict | rel_EN, % | R, pp [95% CI] |")
            print("|---|---|---|---|")
            for ck, x in v["P12d"].items():
                print(f"| {ck} | {x['verdict']} | {x['rel_en_pp']:.2f} | {x['R_pp']:.2f} [{x['R_ci'][0]:.2f}, {x['R_ci'][1]:.2f}] |")
        if v.get("P12e"):
            print("\n### P12e (weights x cache, q4_0/q4_0)")
            print("| model.backend | verdict | R(Q8_0) | R(Q4_K_M) | ΔR (Q4_K_M − Q8_0) [95% CI] | I_pp (shared Q8_0 base) |")
            print("|---|---|---|---|---|---|")
            for mk, x in v["P12e"].items():
                sb = x["descriptive_shared_baseline_q8_f16"]
                print(
                    f"| {mk} | {x['verdict']} | {x['R_q8']:.2f} | {x['R_q4km']:.2f} "
                    f"| {x['delta_R_q4km_minus_q8']:.2f} [{x['delta_R_ci'][0]:.2f}, {x['delta_R_ci'][1]:.2f}] "
                    f"| {sb['interaction_I_pp']:.2f} [{sb['interaction_I_ci'][0]:.2f}, {sb['interaction_I_ci'][1]:.2f}] |"
                )
        if v.get("P12f"):
            print("\n### P12f (Spectra TriLM vs FloatLM, q4_0/q4_0)")
            print("| pair | verdict | ratio_lt4(TriLM) | ratio_lt4(FloatLM) | Δ ratio_lt4 [95% CI] |")
            print("|---|---|---|---|---|")
            for x in v["P12f"]:
                if x["verdict"] == "not_evaluated":
                    print(f"| {x['pair']} | not_evaluated | — | — | — |")
                else:
                    d_str = "—" if "delta_ratio_lt4" not in x else f"{x['delta_ratio_lt4']:.2f} [{x['delta_ratio_lt4_ci'][0]:.2f}, {x['delta_ratio_lt4_ci'][1]:.2f}]"
                    print(f"| {x['pair']} | {x['verdict']} | {x['ratio_lt4_trilm']:.2f} | {x['ratio_lt4_floatlm']:.2f} | {d_str} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
